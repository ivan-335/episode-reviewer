"""Stage runner with per-stage disk cache, then detectors → verifier.

A stage is a module with NAME, VERSION and run(ctx, out_dir) -> json-able dict.
Cache dir = data/cache/<video sha256>/<NAME>@<VERSION>-<chain>, where chain hashes all earlier
stage versions, so bumping one stage re-runs everything downstream of it.
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reviewer.config import settings

Progress = Callable[[str, float], None]


@dataclass
class Ctx:
    src: Path
    sha: str
    root: Path
    results: dict[str, Any] = field(default_factory=dict)
    dirs: dict[str, Path] = field(default_factory=dict)
    timing: dict[str, float] = field(default_factory=dict)

    @property
    def video(self) -> Path:
        return self.dirs["s0_normalize"] / "video.mp4"

    def __getitem__(self, stage: str) -> Any:
        return self.results[stage]


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stages():
    from reviewer.stages import (
        s0_normalize,
        s1_shots,
        s2_speech,
        s3_faces,
        s4_landmarks,
        s5_appearance,
        s6_signals,
        s7_ocr,
        s8_pairs,
        s9_lipsync,
    )  # fmt: skip

    return [s0_normalize, s1_shots, s2_speech, s3_faces, s4_landmarks, s5_appearance, s6_signals, s7_ocr, s8_pairs,
            s9_lipsync]  # fmt: skip


def run_stages(src: Path, until: str | None = None, no_cache: set[str] | frozenset[str] = frozenset(),
               progress: Progress | None = None) -> Ctx:  # fmt: skip
    from reviewer.vlm import client

    client.unload()  # Ollama may hold VRAM from an earlier review; torch/onnx stages need it
    preload_cuda()
    sha = file_sha(src)
    ctx = Ctx(src=src, sha=sha, root=settings.data_dir / "cache" / sha)
    chain = ""
    all_stages = stages()
    for i, st in enumerate(all_stages):
        chain = hashlib.sha1(f"{chain}|{st.NAME}@{st.VERSION}".encode()).hexdigest()[:8]
        out = ctx.root / f"{st.NAME}@{st.VERSION}-{chain}"
        ctx.dirs[st.NAME] = out
        done = out / "result.json"
        if progress:
            progress(st.NAME, i / (len(all_stages) + 2))
        if done.exists() and st.NAME not in no_cache:
            ctx.results[st.NAME] = json.loads(done.read_text())
            ctx.timing[st.NAME] = ctx.results[st.NAME].get("_seconds", 0.0)
        else:
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            res = st.run(ctx, out)
            res["_seconds"] = round(time.perf_counter() - t0, 2)
            done.write_text(json.dumps(res, default=to_json))
            ctx.results[st.NAME] = res
            ctx.timing[st.NAME] = res["_seconds"]
            free_gpu()
        if until and st.NAME.startswith(until):
            break
    return ctx


def to_json(o):
    """numpy scalars/arrays → python (stages may return them)."""
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def preload_cuda() -> None:
    """Load CUDA 12 / cuDNN libs from the nvidia-* wheels process-wide, so onnxruntime and ctranslate2
    (faster-whisper) find them without LD_LIBRARY_PATH."""
    try:
        import onnxruntime as ort

        ort.preload_dlls()
    except (ImportError, AttributeError, OSError):
        pass


def free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def review(src: Path, progress: Progress | None = None, evidence_dir: Path | None = None) -> dict:
    """Full review: stages → candidates → verified issues. Returns the result dict (see app.md)."""
    from reviewer import detectors, verify
    from reviewer.vlm import client

    ctx = run_stages(src, progress=progress)
    t0 = time.perf_counter()
    if progress:
        progress("detectors", 0.8)
    cands = detectors.run_all(ctx)
    ctx.timing["detectors"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    if progress:
        progress("verifier", 0.9)
    issues = verify.verify(ctx, cands, evidence_dir)
    ctx.timing["verify"] = round(time.perf_counter() - t0, 2)
    client.unload()
    return {
        "sha": ctx.sha,
        "video": str(ctx.video),
        "duration": ctx["s0_normalize"]["duration"],
        "issues": [i.model_dump() for i in issues],
        "candidates": len(cands),
        "timing": ctx.timing,
        "model": client.model_name(),
    }
