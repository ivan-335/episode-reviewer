"""S7: RapidOCR twice per second on analysis frames (text regions + confidence)."""

import cv2

from reviewer.stages.s1_shots import shot_at

NAME, VERSION = "s7_ocr", "2"


def ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def run(ctx, out):
    s0, shots = ctx["s0_normalize"], ctx["s1_shots"]["shots"]
    frames_dir = ctx.dirs["s0_normalize"] / "frames"
    fps = s0["frame_fps"]
    engine = ocr_engine()
    items = []
    for fi in range(0, s0["frames"], max(1, int(fps / 2))):  # 2 Hz: short shots of signs are easy to miss at 1 Hz
        img = cv2.imread(str(frames_dir / f"{fi:05d}.jpg"))
        h, w = img.shape[:2]
        r = engine(img)
        if r is None or r.boxes is None:
            continue
        for box, txt, conf in zip(r.boxes, r.txts, r.scores, strict=False):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            items.append({"frame": fi, "t": round(fi / fps, 3), "shot": shot_at(shots, fi / fps), "text": txt,
                          "conf": round(float(conf), 3),
                          "bbox": [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))],
                          "area": round((max(xs) - min(xs)) * (max(ys) - min(ys)) / (w * h), 5),
                          "y": round((min(ys) + max(ys)) / 2 / h, 3)})
    return {"items": items}
