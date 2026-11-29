"""Audio: loudness jumps between dialogue lines, sound cut off at a cut, silence inside speech,
mouth moving with no voice."""

import numpy as np

from reviewer.config import settings
from reviewer.detectors.common import ev_dir, faces, full_crop
from reviewer.detectors.visual import runs
from reviewer.media import images
from reviewer.models import Candidate


def volume_jumps(ctx) -> list[Candidate]:
    L = np.load(ctx.dirs["s6_signals"] / "loudness.npy")
    segs = ctx["s2_speech"]["segments"]
    if len(L) == 0 or len(segs) < 2:
        return []
    levels = []
    for s in segs:
        m = L[(L[:, 0] >= s["start"] + 0.3) & (L[:, 0] <= s["end"])][:, 1]  # M is a 400 ms window → skip onset
        m = m[m > -70]
        levels.append(float(np.median(m)) if len(m) else None)
    out = []
    for i in range(1, len(segs)):
        a, b = levels[i - 1], levels[i]
        if a is None or b is None or segs[i]["start"] - segs[i - 1]["end"] > 3:
            continue
        d = b - a
        if abs(d) >= settings.volume_jump_lu:
            out.append(Candidate(
                t=segs[i]["start"], category="Audio", subtype="volume_jump", detector="ebur128",
                score=float(np.clip(0.4 + (abs(d) - settings.volume_jump_lu) / 10, 0.4, 0.95)),
                claim=f"Dialogue volume jumps {'up' if d > 0 else 'down'} by {abs(d):.0f} LU from the previous line.",
                numbers={"delta_lu": round(d, 1)}, skip_vlm=True))  # fmt: skip
    return out


def cut_artifacts(ctx) -> list[Candidate]:
    rms = np.load(ctx.dirs["s6_signals"] / "rms_db.npy")
    words = [w for s in ctx["s2_speech"]["segments"] for w in s["words"]]
    out = []
    for s in ctx["s1_shots"]["shots"][1:]:
        k = int(s["start"] * 100)
        win = rms[max(0, k - 10) : k + 10]
        around = np.concatenate([rms[max(0, k - 40) : max(0, k - 10)], rms[k + 10 : k + 40]])
        if len(win) == 0 or len(around) == 0:
            continue
        silent = win < settings.cut_silence_db
        t0, t1 = s["start"] - 0.1, s["start"] + 0.1
        cuts_word = any(w["start"] < t0 - 0.05 and w["end"] > t1 + 0.05 for w in words)  # whisper timing is ±0.1 s
        no_speech = not any(w["end"] > t0 - 0.5 and w["start"] < t1 + 0.5 for w in words)
        # a pause between two lines that lands on a cut is normal; only a cut word or an interrupted music/ambience bed is a defect
        if 3 <= silent.sum() <= 30 and (cuts_word or (no_speech and float(np.median(around)) > -40)):
            out.append(Candidate(t=s["start"], category="Audio", subtype="abrupt_cut", detector="cut_rms",
                                 score=0.7, claim="The sound drops out abruptly at the cut.",
                                 numbers={"silent_ms": int(silent.sum() * 10)}, skip_vlm=True))  # fmt: skip
    return out


def dropouts(ctx) -> list[Candidate]:
    """Digital silence (< -80 dB) of 0.25–2 s inside a speech segment, with live audio on both sides.
    Natural pauses in delivered speech/TTS sit around -50…-70 dB; a muted or missing clip is true silence."""
    rms = np.load(ctx.dirs["s6_signals"] / "rms_db.npy")
    segs = ctx["s2_speech"]["segments"]
    out = []
    for r0, r1 in runs(rms < -80):
        dur = (r1 - r0) / 100
        before, after = rms[max(0, r0 - 30) : r0], rms[r1 : r1 + 30]
        if not 0.25 <= dur <= 2.0 or not len(before) or not len(after):
            continue
        if float(np.median(before)) < -40 or float(np.median(after)) < -40:
            continue
        t0, t1 = r0 / 100, r1 / 100
        if not any(s["start"] - 0.3 <= t0 and t1 <= s["end"] + 0.3 for s in segs):
            continue
        out.append(Candidate(t=t0, category="Audio", subtype="missing_voice", detector="speech_dropout", score=0.7,
                             claim=f"The voice cuts out to dead silence for {dur:.1f}s in the middle of a line.",
                             numbers={"gap_s": round(dur, 2)}, skip_vlm=True))  # fmt: skip
    return out


def silent_mouths(ctx) -> list[Candidate]:
    """A face whose mouth clearly moves for >= 1.5 s while VAD hears no speech."""
    mouth = {int(k): v for k, v in ctx["s4_landmarks"]["mouth"].items()}
    vad = ctx["s2_speech"]["vad"]
    F = faces(ctx)
    fps = ctx["s0_normalize"]["frame_fps"]
    win = int(1.5 * fps)
    out = []
    for tr in ctx["s3_faces"]["tracks"]:
        idx = [i for i in tr["faces"] if i in mouth]
        if len(idx) < win:
            continue
        ap = np.array([mouth[i] for i in idx])
        for k in range(0, len(idx) - win + 1, win):
            w = ap[k : k + win]
            t0, t1 = F[idx[k]]["t"], F[idx[k + win - 1]]["t"]
            if w.std() < 0.035 or w.max() < 0.08:
                continue
            if any(v["start"] < t1 + 0.3 and v["end"] > t0 - 0.3 for v in vad):
                continue
            strip = [full_crop(ctx, F[idx[k + j]]["t"], F[idx[k + j]]["bbox"], 0.3) for j in (0, win // 2, win - 1)]
            img = images.save(images.tile_row(strip, ["1", "2", "3"], height=320), ev_dir(ctx) / f"mouth_{idx[k]}.jpg")
            out.append(Candidate(t=t0, category="Audio", subtype="missing_voice", detector="mouth_no_voice",
                                 score=0.55, claim="The character's mouth moves as if speaking but no voice is heard.",
                                 images=[img], numbers={"mouth_std": round(float(w.std()), 3)},
                                 shots=[tr["shot"]]))  # fmt: skip
            break
    return out


def detect(ctx) -> list[Candidate]:
    return volume_jumps(ctx) + cut_artifacts(ctx) + dropouts(ctx) + silent_mouths(ctx)
