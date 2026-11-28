"""Frame grabbing, crops, labelled grids / side-by-sides for VLM evidence."""

from pathlib import Path

import cv2
import numpy as np


def grab(video: Path, t: float) -> np.ndarray:
    """Full-res BGR frame at time t (seconds)."""
    cap = cv2.VideoCapture(str(video))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 25, cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if n > 0:
        t = min(t, (n - 2) / fps)  # container duration can exceed the last decodable frame
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read frame at {t:.2f}s")
    return frame


def crop(img: np.ndarray, box, margin: float = 0.0, up: float = 0.0) -> np.ndarray:
    """box = (x1, y1, x2, y2). margin expands each side by margin*size; up adds extra on top."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = x1 - margin * bw, x2 + margin * bw
    y1, y2 = y1 - margin * bh - up * bh, y2 + margin * bh
    x1, y1, x2, y2 = (int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2)))
    return img[y1:y2, x1:x2].copy() if x2 > x1 and y2 > y1 else img[0:1, 0:1].copy()


def fit(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    scale = max(0.6, img.shape[1] / 400)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 12, th + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def tile_row(images: list[np.ndarray], labels: list[str], height: int = 512, gap: int = 8) -> np.ndarray:
    """Images side by side at equal height, each labelled."""
    out = []
    for im, lb in zip(images, labels, strict=True):
        s = height / im.shape[0]
        out.append(label(cv2.resize(im, (max(1, round(im.shape[1] * s)), height)), lb))
        out.append(np.full((height, gap, 3), 255, np.uint8))
    return np.hstack(out[:-1])


def grid(images: list[np.ndarray], labels: list[str], tile: int = 256, cols: int = 3) -> np.ndarray:
    """Square tiles (letterboxed) in a grid with labels like A1, A2…"""
    tiles = []
    for im, lb in zip(images, labels, strict=True):
        im = fit(im, tile) if max(im.shape[:2]) > tile else cv2.resize(
            im, None, fx=tile / max(im.shape[:2]), fy=tile / max(im.shape[:2]))
        canvas = np.full((tile, tile, 3), 40, np.uint8)
        y, x = (tile - im.shape[0]) // 2, (tile - im.shape[1]) // 2
        canvas[y : y + im.shape[0], x : x + im.shape[1]] = im
        tiles.append(label(canvas, lb))
    while len(tiles) % cols:
        tiles.append(np.full((tile, tile, 3), 40, np.uint8))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def save(img: np.ndarray, path: Path, max_side: int = 1280) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), fit(img, max_side), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)
