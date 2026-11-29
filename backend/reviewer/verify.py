"""S10 verifier: merge → VLM verify (unless gated) → score → severity rules → cap."""

import shutil
from pathlib import Path

from reviewer.config import settings
from reviewer.models import Candidate, Issue
from reviewer.vlm import client

SCHEMA = {
    "type": "object",
    "properties": {"q1": {"type": "boolean"}, "q2": {"type": "boolean"}, "description": {"type": "string"},
                   "severity": {"type": "string", "enum": ["critical", "minor"]}, "confidence": {"type": "number"}},
    "required": ["q1", "q2", "description", "severity", "confidence"],
}  # fmt: skip


def questions() -> dict[str, str]:
    """Per-subtype neutral two-question checks from prompts/verify_questions.md (## subtype sections)."""
    out, key = {}, None
    for line in client.prompt("verify_questions").splitlines():
        if line.startswith("## "):
            key = line[3:].strip()
            out[key] = ""
        elif key:
            out[key] += line + "\n"
    return {k: v.strip() for k, v in out.items()}
CRITICAL = {"face", "age", "missing_voice", "lip_sync", "glitch"}
MINOR = {"lighting", "text", "hook", "pacing", "cliffhanger", "abrupt_cut"}


def merge(cands: list[Candidate]) -> list[Candidate]:
    """Same category+subtype within merge_window → one candidate (highest score wins, evidence unioned).
    Different subtypes stay separate until after verification: merging first would let a rejected claim
    (e.g. a VLM 'location' guess) sink a true one at the same cut (e.g. a measured lighting jump)."""
    out: list[Candidate] = []
    for c in sorted(cands, key=lambda c: c.t):
        prev = next((p for p in reversed(out) if p.category == c.category and p.subtype == c.subtype
                     and abs(p.t - c.t) <= settings.merge_window), None)  # fmt: skip
        if prev is None:
            out.append(c.model_copy(deep=True))
            continue
        hi, lo = (c, prev) if c.score > prev.score else (prev, c)
        merged = hi.model_copy(deep=True)
        merged.t = min(prev.t, c.t) if prev.t != c.t else c.t
        merged.images = list(dict.fromkeys(hi.images + lo.images))[:2]
        merged.numbers = lo.numbers | hi.numbers
        merged.detector = "+".join(dict.fromkeys(hi.detector.split("+") + lo.detector.split("+")))
        merged.score = min(1.0, hi.score + 0.15 * lo.score)  # independent detectors agreeing → more likely real
        merged.skip_vlm = hi.skip_vlm and lo.skip_vlm
        merged.shots = sorted(set(hi.shots + lo.shots))
        out[out.index(prev)] = merged
    return out


def severity(c: Candidate, proposed: str) -> str:
    if c.subtype in CRITICAL:
        return "critical"
    if c.subtype in MINOR:
        return "minor"
    if c.subtype == "volume_jump":
        return "critical" if abs(c.numbers.get("delta_lu", 0)) >= 12 else "minor"
    return proposed if proposed in ("critical", "minor") else "minor"


def check(c: Candidate) -> tuple[float, str, str]:
    """→ (confidence, description, proposed severity)."""
    if c.skip_vlm:
        return 1.0, c.claim, "minor"
    if not c.images:
        return 0.5, c.claim, "minor"  # unverifiable by eye (e.g. short freeze) → half trust
    q = questions().get(c.subtype)
    if q is None:
        return 0.0, c.claim, "minor"  # no neutral check defined → don't trust a VLM yes-man
    r = client.ask(q.replace("{claim}", c.claim), c.images, SCHEMA, system=client.prompt("verify"))
    if "_error" in r or not (r.get("q1") and r.get("q2")):
        return 0.0, c.claim, "minor"
    return float(r.get("confidence", 0)), (r.get("description") or c.claim).strip(), r.get("severity", "minor")


def verify(ctx, cands: list[Candidate], evidence_dir: Path | None = None) -> list[Issue]:
    kept = []
    for c in merge(cands):
        if c.score < settings.keep_score:
            continue  # can't reach the threshold even if the VLM is certain → don't spend a ~12 s call
        conf, desc, sev = check(c)
        final = c.score * conf
        if final >= settings.keep_score:
            kept.append((final, c, desc, sev))
    # after verification: one note per category per merge window (best verified one wins)
    kept.sort(key=lambda k: -k[0])
    deduped: list = []
    for k in kept:
        if not any(d[1].category == k[1].category and abs(d[1].t - k[1].t) <= settings.merge_window for d in deduped):
            deduped.append(k)
    kept = deduped[: settings.max_issues]
    issues = []
    for n, (final, c, desc, sev) in enumerate(sorted(kept, key=lambda k: k[1].t)):
        iid = f"i{n + 1:02d}"
        ev = None
        if evidence_dir and c.images:
            evidence_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(c.images[0], evidence_dir / f"{iid}.jpg")
            ev = f"{iid}.jpg"
        issues.append(Issue(id=iid, timecode=round(c.t, 2), category=c.category, subtype=c.subtype,
                            description=desc, severity=severity(c, sev), confidence=round(final, 3),
                            detector=c.detector, evidence=ev))  # fmt: skip
    return issues
