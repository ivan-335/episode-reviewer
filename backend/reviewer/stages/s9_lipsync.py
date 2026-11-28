"""S9: lip-sync offset. For each speech segment with one clear frontal face in shot, track mouth aperture at full
frame rate and cross-correlate it with the speech loudness envelope over lags −0.5…+0.5 s.

Voice-over (narration while someone silent is on screen) just gives low correlation, so only a *confident*
peak at a non-zero lag is evidence of an offset."""

import json

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from reviewer.config import settings
from reviewer.media.images import crop
from reviewer.stages.s4_landmarks import model_path

NAME, VERSION = "s9_lipsync", "1"


def zs(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


def best_lag(mouth: np.ndarray, env: np.ndarray, fps: float, max_lag: float = 0.5) -> tuple[float, float, float]:
    """→ (lag_s, corr_at_lag, corr_at_0). Positive lag = audio comes after the mouth movement."""
    m, e = zs(mouth), zs(env)
    k = int(max_lag * fps)
    best, best_c, c0 = 0, -1.0, 0.0
    for lag in range(-k, k + 1):
        a, b = (m[: len(m) - lag], e[lag:]) if lag >= 0 else (m[-lag:], e[: len(e) + lag])
        if len(a) < fps:
            continue
        c = float(np.mean(zs(a) * zs(b)))
        if lag == 0:
            c0 = c
        if c > best_c:
            best, best_c = lag, c
    return best / fps, best_c, c0


def run(ctx, out):
    fps = ctx["s0_normalize"]["fps"]
    k = min(ctx["s0_normalize"]["width"], ctx["s0_normalize"]["height"]) / settings.analysis_short_side
    faces = json.loads((ctx.dirs["s3_faces"] / "faces.json").read_text())
    tracks = ctx["s3_faces"]["tracks"]
    rms = np.load(ctx.dirs["s6_signals"] / "rms_db.npy")
    env_full = np.convolve(10 ** (rms / 20), np.ones(5) / 5, mode="same")  # 50 ms smoothing, 10 ms hop
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")), num_faces=1))  # fmt: skip
    cap = cv2.VideoCapture(str(ctx.video))
    results = []
    for seg in ctx["s2_speech"]["segments"]:
        a, b = seg["start"], seg["end"]
        if b - a < 1.5:
            continue
        # the one clear frontal face track covering most of the segment
        cover = []
        for tr in tracks:
            if tr["frontal"] < 2:
                continue
            ov = min(b, tr["end"] + 0.25) - max(a, tr["start"] - 0.25)
            if ov >= 0.7 * (b - a) or ov >= 1.5:
                cover.append((ov, tr))
        if len(cover) != 1:
            continue
        tr = cover[0][1]
        a, b = max(a, tr["start"] - 0.25), min(b, tr["end"] + 0.25)
        if b - a < 1.5:
            continue
        tf = [faces[i] for i in tr["faces"]]
        cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
        ts, ap = [], []
        for n in range(int((b - a) * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            t = a + n / fps
            f = min(tf, key=lambda f: abs(f["t"] - t))
            c = cv2.cvtColor(crop(frame, [v * k for v in f["bbox"]], margin=0.25), cv2.COLOR_BGR2RGB)
            r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(c)))
            if r.face_landmarks:
                p = r.face_landmarks[0]
                ts.append(t)
                ap.append(abs(p[14].y - p[13].y) / (abs(p[152].y - p[10].y) + 1e-6))
        if len(ap) < 0.8 * (b - a) * fps or np.std(ap) < 0.01:
            continue  # face lost too often, or mouth not moving (voice-over)
        env = np.interp(ts, np.arange(len(env_full)) * 0.01, env_full)
        lag, c, c0 = best_lag(np.array(ap), env, fps)
        results.append({"start": round(a, 3), "end": round(b, 3), "track": tr["id"], "shot": tr["shot"],
                        "lag": round(lag, 3), "corr": round(c, 3), "corr0": round(c0, 3), "text": seg["text"]})  # fmt: skip
    cap.release()
    lm.close()
    return {"segments": results}
