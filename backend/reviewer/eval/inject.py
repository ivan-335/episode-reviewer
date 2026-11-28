"""Synthetic defect injector: clean clip + seed → defective clip + ground truth with exact timecodes.

Tests detector recall and timecode accuracy (not semantic judgement). Defects are placed >= 3 s apart,
away from cuts (except the audio cut, which sits on one).
"""

import json
import random
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

from reviewer.media import ffmpeg

DEFECTS = ["lighting", "glitch", "freeze", "volume_jump", "dropout", "audio_cut", "lipsync"]
GT = {
    "lighting": ("Continuity", "lighting", "minor", "Lighting on the scene jumps (brighter and warmer) at this shot."),
    "glitch": ("Visual defect", "glitch", "critical", "Corrupted frames flash on screen."),
    "freeze": ("Visual defect", "glitch", "critical", "The picture freezes for a moment mid-shot."),
    "volume_jump": ("Audio", "volume_jump", "minor", "This line is much louder than the surrounding dialogue."),
    "dropout": ("Audio", "missing_voice", "critical", "The voice cuts out in the middle of the line."),
    "audio_cut": ("Audio", "abrupt_cut", "minor", "Sound drops out with a click at the cut."),
    "lipsync": ("Visual defect", "lip_sync", "critical", "The voice is out of sync with the lips on this line."),
}


def plan(shots: list[dict], segs: list[dict], duration: float, rng: random.Random, n: int) -> list[dict]:
    """Choose n defects with positions >= 3 s apart. Returns [{kind, t, t_end, ...}]."""
    cuts = [s["start"] for s in shots[1:]]
    taken: list[float] = []

    def free(t: float) -> bool:
        return 1.0 < t < duration - 1.0 and all(abs(t - u) >= 3 for u in taken)

    def away_from_cuts(t: float, gap: float = 0.6) -> bool:
        return all(abs(t - c) >= gap for c in cuts)

    out = []
    kinds = rng.sample(DEFECTS, k=len(DEFECTS))
    for kind in kinds:
        if len(out) >= n:
            break
        for _ in range(200):
            if kind == "lighting":
                cands = [s for s in shots[1:] if s["end"] - s["start"] >= 1.5]
                if not cands:
                    break
                s = rng.choice(cands)
                d = {"kind": kind, "t": s["start"], "t_end": s["end"]}
            elif kind in ("glitch", "freeze"):
                cands = [s for s in shots if s["end"] - s["start"] >= 2.0]
                if not cands:
                    break
                s = rng.choice(cands)
                t = rng.uniform(s["start"] + 0.6, s["end"] - 1.0)
                d = {"kind": kind, "t": t, "frames": rng.randint(2, 4) if kind == "glitch" else 12}
            elif kind == "volume_jump":
                cands = [g for g in segs if g["end"] - g["start"] >= 1.2]
                if not cands:
                    break
                g = rng.choice(cands)
                d = {"kind": kind, "t": g["start"], "t_end": g["end"], "db": 9.0}
            elif kind == "lipsync":
                cands = [g for g in segs if g["end"] - g["start"] >= 2.0]
                if not cands:
                    break
                g = rng.choice(cands)
                d = {"kind": kind, "t": g["start"], "t_end": g["end"], "shift": rng.uniform(0.3, 0.45)}
            elif kind == "dropout":
                cands = [g for g in segs if g["end"] - g["start"] >= 2.0]
                if not cands:
                    break
                g = rng.choice(cands)
                t = rng.uniform(g["start"] + 0.3, g["end"] - 1.2)
                d = {"kind": kind, "t": t, "t_end": t + rng.uniform(0.6, 1.0)}
            else:  # audio_cut
                if not cuts:
                    break
                d = {"kind": kind, "t": rng.choice(cuts)}
            if free(d["t"]) and (kind in ("lighting", "audio_cut", "volume_jump", "lipsync") or away_from_cuts(d["t"])):
                taken.append(d["t"])
                out.append(d)
                break
    return sorted(out, key=lambda d: d["t"])


def corrupt(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Block corruption + RGB split — looks like a decode/render glitch."""
    f = frame.copy()
    h, w = f.shape[:2]
    for _ in range(12):
        bh, bw = rng.integers(h // 20, h // 5), rng.integers(w // 10, w // 2)
        y, x = rng.integers(0, h - bh), rng.integers(0, w - bw)
        f[y : y + bh, x : x + bw] = np.roll(f[y : y + bh, x : x + bw], int(rng.integers(20, 120)), axis=1)
    f[..., 2] = np.roll(f[..., 2], 18, axis=1)
    return f


def inject(video: Path, seed: int, out_dir: Path, n: int = 3) -> tuple[Path, Path]:
    from reviewer import pipeline

    ctx = pipeline.run_stages(video, until="s2")  # shots + speech of the clean clip
    shots, segs = ctx["s1_shots"]["shots"], ctx["s2_speech"]["segments"]
    info = ffmpeg.probe(ctx.video)
    rng = random.Random(seed)
    defects = plan(shots, segs, info["duration"], rng, n)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{video.stem}_inj{seed}"
    out_video, out_gt = out_dir / f"{name}.mp4", out_dir / f"{name}.json"
    fps = info["fps"]

    # --- audio (48 kHz mono float) ---
    wav48 = out_dir / f"{name}_clean.wav"
    ffmpeg.extract_wav(ctx.video, wav48, rate=48000)
    audio, rate = ffmpeg.read_wav(wav48)
    audio = audio.copy()
    for d in defects:
        a, b = int(d["t"] * rate), int(d.get("t_end", d["t"]) * rate)
        if d["kind"] == "volume_jump":
            audio[a:b] *= 10 ** (d["db"] / 20)
        elif d["kind"] == "dropout":
            audio[a:b] = 0
        elif d["kind"] == "lipsync":  # this line's audio arrives `shift` s late
            k = int(d["shift"] * rate)
            seg = audio[a:b].copy()
            audio[a : a + k] = 0
            audio[a + k : b] = seg[: b - a - k]
        elif d["kind"] == "audio_cut":
            k = int(0.08 * rate)
            audio[a - k // 2 : a + k // 2] = 0
            audio[a + k // 2 : a + k // 2 + 8] = 0.9  # click
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    wav_out = out_dir / f"{name}.wav"
    with wave.open(str(wav_out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())

    # --- video: stream frames through, modify, pipe to ffmpeg ---
    cap = cv2.VideoCapture(str(ctx.video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
         "-i", "-", "-i", str(wav_out), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", str(out_video)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    nrng = np.random.default_rng(seed)
    held = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        for d in defects:
            if d["kind"] == "lighting" and d["t"] <= t < d["t_end"]:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.int16)
                lab[..., 0] += 38  # ≈ +15 L*
                lab[..., 2] += 12  # warmer
                frame = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
            elif d["kind"] == "glitch" and int(round(d["t"] * fps)) <= i < int(round(d["t"] * fps)) + d["frames"]:
                frame = corrupt(frame, nrng)
            elif d["kind"] == "freeze":
                k0 = int(round(d["t"] * fps))
                if i == k0:
                    held = frame.copy()
                if k0 <= i < k0 + d["frames"] and held is not None:
                    frame = held
        assert enc.stdin is not None
        enc.stdin.write(frame.tobytes())
        i += 1
    cap.release()
    assert enc.stdin is not None
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    wav48.unlink(missing_ok=True)
    wav_out.unlink(missing_ok=True)

    notes = []
    for k, d in enumerate(defects):
        cat, sub, sev, desc = GT[d["kind"]]
        notes.append({"id": f"{name}-n{k + 1:02d}", "t": round(d["t"], 2), "t_end": d.get("t_end"), "category": cat,
                      "subtype": sub, "description": desc, "severity": sev})  # fmt: skip
    out_gt.write_text(json.dumps({"episode": name, "video": str(out_video.resolve()), "source": "injected",
                                  "notes": notes}, indent=2))  # fmt: skip
    return out_video, out_gt
