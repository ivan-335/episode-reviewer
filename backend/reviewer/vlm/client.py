"""One VLM interface: ask(prompt, images, schema) -> dict. Backend chosen by settings.vlm_backend.

Every call is cached on disk by hash(model, prompt, image bytes, schema), so re-running the pipeline
after tuning a threshold only pays for new questions. Every real call is appended to calls.jsonl.
"""

import base64
import hashlib
import json
import threading
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

from reviewer.config import settings
from reviewer.media.images import fit

PROMPTS = Path(__file__).parent / "prompts"
_lock = threading.Lock()
stats = {"calls": 0, "cached": 0, "seconds": 0.0}


def prompt(name: str, **kw) -> str:
    text = (PROMPTS / f"{name}.md").read_text()
    for k, v in kw.items():
        text = text.replace("{" + k + "}", str(v))
    return text


def model_name() -> str:
    return settings.vlm_model if settings.vlm_backend == "ollama" else settings.gemini_model


def _jpeg(img) -> bytes:
    if isinstance(img, (str, Path)):
        img = cv2.imread(str(img))
    assert isinstance(img, np.ndarray), "image must be a path or BGR array"
    ok, buf = cv2.imencode(".jpg", fit(img, settings.vlm_max_side), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


def ask(text: str, images: list | tuple = (), schema: dict | None = None, model: str | None = None,
        system: str = "", num_ctx: int = 8192) -> dict:
    """Put fixed instructions in `system`: it precedes the images, so Ollama reuses its KV cache across calls."""
    model = model or model_name()
    jpgs = [_jpeg(i) for i in images]
    h = hashlib.sha256(json.dumps([settings.vlm_backend, model, system, text, schema, num_ctx], sort_keys=True).encode())
    for j in jpgs:
        h.update(hashlib.sha256(j).digest())
    cache = settings.data_dir / "cache" / "vlm" / f"{h.hexdigest()[:32]}.json"
    if cache.exists():
        stats["cached"] += 1
        return json.loads(cache.read_text())

    t0 = time.perf_counter()
    with _lock:  # one VLM call at a time; the GPU is shared
        raw = (_ollama(text, jpgs, schema, model, system, num_ctx) if settings.vlm_backend == "ollama"
               else _gemini(text, jpgs, schema, model, system))  # fmt: skip
    dt = time.perf_counter() - t0
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        out = {"_error": "bad json", "_raw": raw[:500]}
    stats["calls"] += 1
    stats["seconds"] += dt
    cache.parent.mkdir(parents=True, exist_ok=True)
    if "_error" not in out:
        cache.write_text(json.dumps(out))
    with open(settings.data_dir / "calls.jsonl", "a") as f:
        f.write(json.dumps({"ts": time.time(), "model": model, "prompt": text[:80], "images": len(jpgs),
                            "seconds": round(dt, 2), "ok": "_error" not in out}) + "\n")  # fmt: skip
    return out


def _ollama(text: str, jpgs: list[bytes], schema: dict | None, model: str, system: str, num_ctx: int) -> str:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": text, "images": [base64.b64encode(j).decode() for j in jpgs]})
    body = {
        "model": model,
        "messages": msgs,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": num_ctx, "seed": 0},
    }
    if schema:
        body["format"] = schema
    r = httpx.post(f"{settings.ollama_url}/api/chat", json=body, timeout=settings.vlm_timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def _gemini(text: str, jpgs: list[bytes], schema: dict | None, model: str, system: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    parts = [types.Part.from_bytes(data=j, mime_type="image/jpeg") for j in jpgs] + [text]
    cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                      response_json_schema=schema, system_instruction=system or None)  # fmt: skip
    for attempt in range(4):  # free tier rate limits → back off
        try:
            return client.models.generate_content(model=model, contents=parts, config=cfg).text or "{}"
        except Exception:
            if attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))
    return "{}"


def unload() -> None:
    """Ask Ollama to drop every loaded model from VRAM and wait until it has (no-op if Ollama is down)."""
    if settings.vlm_backend != "ollama":
        return
    try:
        for _ in range(30):
            loaded = [m["name"] for m in httpx.get(f"{settings.ollama_url}/api/ps", timeout=10).json().get("models", [])]
            if not loaded:
                return
            for m in loaded:
                httpx.post(f"{settings.ollama_url}/api/generate", json={"model": m, "keep_alive": 0}, timeout=30)
            time.sleep(1)
    except httpx.HTTPError:
        pass
