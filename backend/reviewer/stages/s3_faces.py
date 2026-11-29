"""S3: InsightFace (SCRFD + ArcFace + genderage + pose) on analysis frames → per-shot tracks → characters."""

import json

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from reviewer.config import settings
from reviewer.pipeline import to_json
from reviewer.stages.s1_shots import shot_at

NAME, VERSION = "s3_faces", "3"


def face_app():
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", root=str(settings.models_dir / "insightface"),
                       allowed_modules=["detection", "recognition", "genderage", "landmark_3d_68"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])  # fmt: skip
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def detect_faces(app, img):
    """Detect on the frame and on a 25%-padded copy: extreme close-ups cut by the frame edge (common in
    microdramas) are only found with padding, small faces only without. Padded hits are added if new."""
    faces = list(app.get(img))
    p = int(0.25 * max(img.shape[:2]))
    for f in app.get(cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))):
        f.bbox = f.bbox - p
        f.kps = f.kps - p
        if all(iou(f.bbox, g.bbox) < 0.3 for g in faces):
            faces.append(f)
    return faces


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def run(ctx, out):
    s0, shots = ctx["s0_normalize"], ctx["s1_shots"]["shots"]
    frames = sorted((ctx.dirs["s0_normalize"] / "frames").glob("*.jpg"))
    app = face_app()
    faces, embs = [], []
    for fi, path in enumerate(frames):
        t = fi / s0["frame_fps"]
        img = cv2.imread(str(path))
        for f in detect_faces(app, img):
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            if min(x2 - x1, y2 - y1) < settings.face_min_px or f.det_score < settings.face_min_score:
                continue
            pose = getattr(f, "pose", None)
            faces.append({"i": len(faces), "frame": fi, "t": round(t, 3), "shot": shot_at(shots, t),
                          "bbox": [round(x1), round(y1), round(x2), round(y2)], "score": round(float(f.det_score), 3),
                          "yaw": round(float(pose[1]), 1) if pose is not None else 0.0,
                          "age": int(getattr(f, "age", 0) or 0), "gender": int(getattr(f, "gender", -1))})
            embs.append(f.normed_embedding.astype(np.float32))
    del app
    E = np.array(embs, np.float32).reshape(-1, 512)
    tracks = build_tracks(faces, E)
    T = np.array([t.pop("emb") for t in tracks], np.float32).reshape(-1, 512)
    chars = cluster(tracks, T)
    for f in faces:
        f["char"] = tracks[f["track"]]["char"]
    np.save(out / "face_emb.npy", E)
    np.save(out / "track_emb.npy", T)
    (out / "faces.json").write_text(json.dumps(faces, default=to_json))
    return {"tracks": tracks, "characters": chars, "n_faces": len(faces)}


def build_tracks(faces: list[dict], E: np.ndarray) -> list[dict]:
    """Greedy per-shot tracking: same shot, consecutive-ish frame, IoU or embedding match."""
    tracks: list[dict] = []
    for f in faces:
        best, best_s = None, 0.0
        for tr in tracks:
            last = faces[tr["faces"][-1]]
            if tr["shot"] != f["shot"] or last["frame"] == f["frame"] or f["frame"] - last["frame"] > 8:
                continue
            s = max(float(E[f["i"]] @ E[last["i"]]), iou(f["bbox"], last["bbox"]))
            if s > best_s:
                best, best_s = tr, s
        if best is not None and best_s >= settings.track_sim:
            best["faces"].append(f["i"])
            f["track"] = best["id"]
        else:
            tracks.append({"id": len(tracks), "shot": f["shot"], "faces": [f["i"]]})
            f["track"] = tracks[-1]["id"]
    for tr in tracks:
        idx = tr["faces"]
        frontal = [i for i in idx if abs(faces[i]["yaw"]) < 35]
        tr["frontal"] = len(frontal)
        m = E[frontal or idx].mean(0)
        tr["emb"] = m / (np.linalg.norm(m) + 1e-9)
        tr["frames"] = sorted({faces[i]["frame"] for i in idx})
        sims = E[idx] @ E[idx].T
        tr["min_sim"] = round(float(sims.min()), 3)
        tr["best_face"] = max(idx, key=lambda i: faces[i]["score"] * (faces[i]["bbox"][2] - faces[i]["bbox"][0]))
        tr["worst_face"] = min(idx, key=lambda i: faces[i]["score"])
        tr["age"] = float(np.median([faces[i]["age"] for i in idx]))
        tr["start"], tr["end"] = faces[idx[0]]["t"], faces[idx[-1]]["t"]
    return tracks


def cluster(tracks: list[dict], T: np.ndarray) -> list[dict]:
    """Average-linkage clustering of track embeddings; tracks visible in the same frame can't merge."""
    n = len(tracks)
    if n == 0:
        return []
    if n == 1:
        tracks[0]["char"] = 0
        labels = np.array([1])
    else:
        D = np.clip(1 - T @ T.T, 0, 2)
        for a in range(n):
            for b in range(a + 1, n):
                if tracks[a]["shot"] == tracks[b]["shot"] and set(tracks[a]["frames"]) & set(tracks[b]["frames"]):
                    D[a, b] = D[b, a] = 2.0
        np.fill_diagonal(D, 0)
        labels = fcluster(linkage(squareform(D, checks=False), "average"), settings.char_cluster_dist, "distance")
    # stable ids: biggest character (most faces) = 0
    sizes = {lb: sum(len(tracks[i]["faces"]) for i in np.where(labels == lb)[0]) for lb in set(labels)}
    order = {lb: k for k, lb in enumerate(sorted(sizes, key=lambda x: -sizes[x]))}
    chars = []
    for lb, cid in sorted(order.items(), key=lambda x: x[1]):
        members = [int(i) for i in np.where(labels == lb)[0]]
        c = T[members].mean(0)
        for i in members:
            tracks[i]["char"] = cid
        chars.append({"id": cid, "tracks": members, "shots": sorted({tracks[i]["shot"] for i in members}),
                      "n_faces": sizes[lb], "centroid": (c / (np.linalg.norm(c) + 1e-9)).round(5).tolist()})
    return chars
