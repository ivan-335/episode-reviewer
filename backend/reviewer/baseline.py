"""B0 — the 'whole video → VLM + prompt' approach (our stand-in for the client's current version).

Frames at 1 fps, tiled 3x3 into timestamped contact sheets, all sent in ONE call with a generic prompt.
Same output schema as the real pipeline, so the eval treats both identically."""

import time

from reviewer import pipeline
from reviewer.media import images
from reviewer.vlm import client

SCHEMA = {
    "type": "object",
    "properties": {"issues": {"type": "array", "items": {"type": "object", "properties": {
        "t": {"type": "number"}, "description": {"type": "string"},
        "category": {"type": "string", "enum": ["Character consistency", "Continuity", "Visual defect", "Audio", "Story"]},
        "severity": {"type": "string", "enum": ["critical", "minor"]}},
        "required": ["t", "category", "description", "severity"]}}},
    "required": ["issues"],
}  # fmt: skip


def review(src):
    t0 = time.perf_counter()
    ctx = pipeline.run_stages(src, until="s2")
    dur = ctx["s0_normalize"]["duration"]
    frames = [images.grab(ctx.video, t + 0.5) for t in range(int(dur))]
    sheets = [images.grid(frames[k : k + 9], [f"{k + j}s" for j in range(len(frames[k : k + 9]))], tile=320)
              for k in range(0, len(frames), 9)]  # fmt: skip
    transcript = " ".join(f"[{s['start']:.0f}s] {s['text']}" for s in ctx["s2_speech"]["segments"])
    r = client.ask(client.prompt("baseline", transcript=transcript or "(none)"), sheets, SCHEMA, num_ctx=16384)  # 32k doesn't fit next to the model in 6 GB
    issues = []
    for n, it in enumerate(sorted(r.get("issues", []), key=lambda i: i.get("t", 0))):
        issues.append({"id": f"b{n + 1:02d}", "timecode": float(it.get("t", 0)), "category": it.get("category", "Visual defect"),
                       "subtype": "", "description": it.get("description", ""), "severity": it.get("severity", "minor"),
                       "confidence": 1.0, "detector": "baseline", "evidence": None})  # fmt: skip
    client.unload()
    return {"duration": dur, "issues": issues, "timing": {"total": round(time.perf_counter() - t0, 1)},
            "model": client.model_name()}
