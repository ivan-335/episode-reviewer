"""FastAPI app: upload → queued review job → status/result, video (range requests), evidence images.

No DB: data/jobs/<uuid>/{status.json, result.json, video.mp4, evidence/}. One worker thread, one review at a
time, queue capped. Jobs (and, in demo mode, the analysis cache) are deleted after 24 h.
"""

import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from reviewer.config import REPO, settings
from reviewer.media.ffmpeg import MediaError, probe

JOBS = settings.data_dir / "jobs"
QUEUE: queue.Queue = queue.Queue(maxsize=3)
TTL = 24 * 3600
EVIDENCE_RE = re.compile(r"^i\d{2}\.jpg$")
_uploads: dict[str, deque] = defaultdict(deque)


def job_dir(job_id: str) -> Path:
    try:
        return JOBS / str(uuid.UUID(job_id))  # only validated UUIDs ever reach the filesystem
    except ValueError:
        raise HTTPException(404, "not found") from None


def write_status(d: Path, **kw) -> None:
    p = d / "status.json"
    st = json.loads(p.read_text()) if p.exists() else {}
    st.update(kw)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(p)  # atomic: pollers never read a half-written file


def worker() -> None:
    from reviewer import pipeline

    while True:
        d, src = QUEUE.get()
        try:
            write_status(d, state="running", stage="starting", progress=0.0)
            result = pipeline.review(src, progress=lambda s, p, d=d: write_status(d, stage=s, progress=round(p, 3)),
                                     evidence_dir=d / "evidence")  # fmt: skip
            shutil.copy(result.pop("video"), d / "video.mp4")
            (d / "result.json").write_text(json.dumps(result | {"id": d.name}))
            write_status(d, state="done", stage="done", progress=1.0, finished_at=time.time())
        except MediaError as e:
            write_status(d, state="failed", error=str(e), finished_at=time.time())
        except Exception as e:  # noqa: BLE001 — never kill the worker; log server-side, generic message to client
            print(f"job {d.name} failed: {e!r}")
            write_status(d, state="failed", error="review failed", finished_at=time.time())
        finally:
            src.unlink(missing_ok=True)  # the original upload is never kept
            QUEUE.task_done()


def cleanup() -> None:
    now = time.time()
    roots = [JOBS] + ([settings.data_dir / "cache"] if settings.demo_mode else [])
    for root in roots:
        if not root.exists():
            continue
        for d in root.iterdir():
            if d.is_dir() and now - d.stat().st_mtime > TTL:
                shutil.rmtree(d, ignore_errors=True)


def janitor() -> None:
    while True:
        cleanup()
        time.sleep(3600)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    JOBS.mkdir(parents=True, exist_ok=True)
    # jobs interrupted by a restart can't resume: mark them failed so the UI stops polling
    for st in JOBS.glob("*/status.json"):
        if json.loads(st.read_text()).get("state") in ("queued", "running"):
            write_status(st.parent, state="failed", error="server restarted")
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()
    yield


app = FastAPI(title="Episode Reviewer", lifespan=lifespan,
              docs_url=None if settings.demo_mode else "/docs", redoc_url=None, openapi_url=None if settings.demo_mode else "/openapi.json")  # fmt: skip


def client_ip(req: Request) -> str:
    return req.headers.get("cf-connecting-ip") or (req.client.host if req.client else "?")


@app.post("/api/reviews", status_code=201)
async def create_review(req: Request, file: UploadFile):
    if settings.demo_mode:
        hits, now = _uploads[client_ip(req)], time.time()
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= 5:
            raise HTTPException(429, "upload limit reached, try again later")
        hits.append(now)
    if QUEUE.full():
        raise HTTPException(429, "reviewer is busy, try again in a few minutes")
    job_id = str(uuid.uuid4())
    d = JOBS / job_id
    d.mkdir(parents=True)
    src = d / "upload.bin"  # never use the client's filename on disk
    limit, size = settings.max_upload_mb * 1024 * 1024, 0
    with open(src, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                f.close()
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(413, f"file larger than {settings.max_upload_mb} MB")
            f.write(chunk)
    try:
        info = probe(src)
        from reviewer.stages.s0_normalize import validate

        validate(info)
    except MediaError as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(415, f"not a usable video: {e}") from None
    write_status(d, id=job_id, state="queued", stage="queued", progress=0.0, started_at=time.time(),
                 finished_at=None, error=None, filename=Path(file.filename or "video").name[:120])  # fmt: skip
    try:
        QUEUE.put_nowait((d, src))
    except queue.Full:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(429, "reviewer is busy, try again in a few minutes") from None
    return {"id": job_id}


@app.get("/api/reviews/{job_id}")
def get_review(job_id: str):
    d = job_dir(job_id)
    if not (d / "status.json").exists():
        raise HTTPException(404, "not found")
    out = {"status": json.loads((d / "status.json").read_text())}
    if (d / "result.json").exists():
        out["result"] = json.loads((d / "result.json").read_text())
    return out


@app.get("/api/reviews/{job_id}/video")
def get_video(job_id: str):
    p = job_dir(job_id) / "video.mp4"
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="video/mp4")  # Starlette handles Range requests


@app.get("/api/reviews/{job_id}/evidence/{name}")
def get_evidence(job_id: str, name: str):
    if not EVIDENCE_RE.match(name):
        raise HTTPException(404, "not found")
    p = job_dir(job_id) / "evidence" / name
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/health")
def health():
    ok = {"queue": QUEUE.qsize(), "backend": settings.vlm_backend, "model": settings.vlm_model}
    if settings.vlm_backend == "ollama":
        try:
            tags = httpx.get(f"{settings.ollama_url}/api/tags", timeout=5).json()
            ok["vlm_ready"] = any(m["name"] == settings.vlm_model for m in tags.get("models", []))
        except httpx.HTTPError:
            ok["vlm_ready"] = False
    return ok


FRONTEND = Path(os.environ.get("REVIEWER_FRONTEND") or REPO / "frontend" / "out")
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
