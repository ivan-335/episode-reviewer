"""S4: MediaPipe hands on analysis frames + mouth aperture per detected face (for missing-voice / lip-sync)."""

import json
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from reviewer.config import settings
from reviewer.media.images import crop
from reviewer.stages.s1_shots import shot_at

NAME, VERSION = "s4_landmarks", "1"
MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}


def model_path(name: str) -> str:
    p = settings.data_dir / "models" / "mediapipe" / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODELS[name], p)
    return str(p)


def run(ctx, out):
    s0, shots = ctx["s0_normalize"], ctx["s1_shots"]["shots"]
    frames = sorted((ctx.dirs["s0_normalize"] / "frames").glob("*.jpg"))
    faces = json.loads((ctx.dirs["s3_faces"] / "faces.json").read_text())
    by_frame: dict[int, list[dict]] = {}
    for f in faces:
        by_frame.setdefault(f["frame"], []).append(f)

    hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("hand_landmarker.task")),
        num_hands=4, min_hand_detection_confidence=0.4))  # fmt: skip
    face_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")), num_faces=1))  # fmt: skip

    hands, mouth = [], {}
    for fi, path in enumerate(frames):
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hand_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        t = fi / s0["frame_fps"]
        for lms, hd in zip(res.hand_landmarks, res.handedness, strict=False):
            xs, ys = [p.x * w for p in lms], [p.y * h for p in lms]
            box = [min(xs), min(ys), max(xs), max(ys)]
            hands.append({"frame": fi, "t": round(t, 3), "shot": shot_at(shots, t),
                          "bbox": [round(v) for v in box], "size": round(max(box[2] - box[0], box[3] - box[1])),
                          "score": round(hd[0].score, 3), "side": hd[0].category_name})  # fmt: skip
        for f in by_frame.get(fi, []):
            c = cv2.cvtColor(crop(img, f["bbox"], margin=0.25), cv2.COLOR_BGR2RGB)
            r = face_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=c.copy()))
            if r.face_landmarks:
                lm = r.face_landmarks[0]
                face_h = abs(lm[152].y - lm[10].y) + 1e-6
                mouth[f["i"]] = round(abs(lm[14].y - lm[13].y) / face_h, 4)
    hand_lm.close()
    face_lm.close()
    return {"hands": hands, "mouth": mouth}
