"""S5: DINOv2 embeddings of hair / torso crops per face track; Lab background stats at each shot edge."""

import json

import cv2
import numpy as np

from reviewer.media.dino import embedder
from reviewer.media.images import crop

NAME, VERSION = "s5_appearance", "3"


def hair_box(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] - 0.3 * w, b[1] - 0.6 * h, b[2] + 0.3 * w, b[1] + 0.45 * h]


def torso_box(b):
    w, h = b[2] - b[0], b[3] - b[1]
    cx = (b[0] + b[2]) / 2
    return [cx - 1.25 * w, b[3] + 0.1 * h, cx + 1.25 * w, b[3] + 3 * h]


def bg_lab(img: np.ndarray, boxes: list) -> list[float]:
    """Mean/std of L, a, b over the frame with person regions (face + torso) masked out."""
    mask = np.ones(img.shape[:2], bool)
    for b in boxes:
        for r in (b, torso_box(b)):
            x1, y1, x2, y2 = (int(max(0, v)) for v in r)
            mask[y1:y2, x1:x2] = False
    if mask.mean() < 0.15:  # frame is all person → use everything
        mask[:] = True
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)[mask]
    lab[:, 0] *= 100 / 255
    lab[:, 1:] -= 128
    return [round(float(v), 2) for v in (*lab.mean(0), *lab.std(0))]


def run(ctx, out):
    s0, shots = ctx["s0_normalize"], ctx["s1_shots"]["shots"]
    faces = json.loads((ctx.dirs["s3_faces"] / "faces.json").read_text())
    tracks = ctx["s3_faces"]["tracks"]
    frames_dir = ctx.dirs["s0_normalize"] / "frames"

    hair, torso, skin = [], [], []
    for tr in tracks:
        f = faces[tr["best_face"]]
        img = cv2.imread(str(frames_dir / f"{f['frame']:05d}.jpg"))
        hair.append(crop(img, hair_box(f["bbox"])))
        torso.append(crop(img, torso_box(f["bbox"])))
        x1, y1, x2, y2 = f["bbox"]
        w, h = x2 - x1, y2 - y1
        c = crop(img, [x1 + 0.3 * w, y1 + 0.35 * h, x2 - 0.3 * w, y2 - 0.2 * h])  # cheeks/nose: skin, little hair
        lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        lab[:, 0] *= 100 / 255
        lab[:, 1:] -= 128
        skin.append([round(float(v), 2) for v in np.median(lab, 0)])
    embed = embedder()
    np.save(out / "hair.npy", embed(hair))
    np.save(out / "torso.npy", embed(torso))
    # whole-frame embeddings of each shot's first/last keyframe → cheap "same scene?" prior for S8
    kf = [cv2.imread(s["keyframes"][k]) for s in shots for k in ("first", "last")]
    np.save(out / "edge_frames.npy", embed(kf).reshape(len(shots), 2, -1))
    del embed

    # background colour at shot edges, from analysis frames nearest to the shot's first/last keyframe
    fps, n = s0["frame_fps"], s0["frames"]
    by_frame: dict[int, list] = {}
    for f in faces:
        by_frame.setdefault(f["frame"], []).append(f["bbox"])
    edges = []
    for s in shots:
        row = {}
        for name, t in (("first", s["start"] + 0.1), ("last", s["end"] - 0.15)):
            fi = int(min(n - 1, max(0, round(t * fps))))
            img = cv2.imread(str(frames_dir / f"{fi:05d}.jpg"))
            row[name] = bg_lab(img, by_frame.get(fi, []))
        edges.append(row)
    return {"edges": edges, "skin": skin}  # skin[i] = median Lab of track i's face centre
