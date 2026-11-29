"""Story: one text call over shots + transcript for hook / pacing / cliffhanger. Strictly capped."""

from reviewer.models import Candidate
from reviewer.vlm import client

SCHEMA = {
    "type": "object",
    "properties": {"notes": {"type": "array", "items": {"type": "object", "properties": {
        "subtype": {"type": "string", "enum": ["hook", "pacing", "cliffhanger"]}, "t": {"type": "number"},
        "t_end": {"type": "number"},
        "note": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["subtype", "t", "t_end", "note", "confidence"]}}},
    "required": ["notes"],
}  # fmt: skip


def detect(ctx) -> list[Candidate]:
    dur = ctx["s0_normalize"]["duration"]
    segs = ctx["s2_speech"]["segments"]
    if not segs:
        return []  # no dialogue → too little to judge story from
    shots = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] shot {s['idx']}" for s in ctx["s1_shots"]["shots"])
    transcript = "\n".join(f"[{s['start']:.1f}] {s['text']}" for s in segs)
    r = client.ask(client.prompt("story", duration=f"{dur:.0f}", shots=shots, transcript=transcript), [], SCHEMA)
    out = []
    for n in r.get("notes", []):
        t, t_end, sub = float(n.get("t", 0)), float(n.get("t_end", 0)), n.get("subtype")
        # the LLM's claim must fit its own rubric, checked deterministically
        fits = {"hook": t <= 3.0, "cliffhanger": t >= dur - 6, "pacing": t_end - t >= 8}.get(sub, False)
        if float(n.get("confidence", 0)) < 0.8 or not fits:
            continue
        out.append(Candidate(t=float(min(max(t, 0), dur)), category="Story", subtype=sub, detector="story_llm",
                             score=round(0.5 * float(n["confidence"]), 3), claim=n["note"], skip_vlm=True))  # fmt: skip
    return sorted(out, key=lambda c: -c.score)[:1]  # story is subjective → at most one note
