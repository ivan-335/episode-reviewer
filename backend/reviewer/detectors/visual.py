"""Visual defects: malformed hands / faces (crops → VLM grid), glitch & freeze (frame diff), garbled text (OCR)."""

import re

import cv2
import numpy as np
from wordfreq import zipf_frequency

from reviewer.config import settings
from reviewer.detectors.common import ev_dir, faces, full_crop
from reviewer.media import images
from reviewer.models import Candidate
from reviewer.vlm import client

GRID_SCHEMA = {
    "type": "object",
    "properties": {"bad": {"type": "array", "items": {"type": "object", "properties": {
        "tile": {"type": "string"}, "problem": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["tile", "problem", "confidence"]}}},
    "required": ["bad"],
}  # fmt: skip


def grid_check(ctx, items: list[dict], crops: list[np.ndarray], prompt_name: str, tag: str) -> list[tuple[dict, dict]]:
    """Ask the VLM about crops 6 at a time; return (item, verdict) for flagged tiles."""
    flagged = []
    for g in range(0, len(crops), 6):
        labels = [f"{chr(65 + g // 6 % 26)}{k + 1}" for k in range(len(crops[g : g + 6]))]
        img = images.grid(crops[g : g + 6], labels)
        images.save(img, ev_dir(ctx) / f"{tag}_grid_{g // 6:02d}.jpg")
        r = client.ask(client.prompt(prompt_name, labels=", ".join(labels)), [img], GRID_SCHEMA)
        for b in r.get("bad", []):
            if b.get("tile") in labels and float(b.get("confidence", 0)) >= 0.5:
                flagged.append((items[g + labels.index(b["tile"])], b))
    return flagged


def hands(ctx) -> list[Candidate]:
    per_shot: dict[int, list[dict]] = {}
    for h in ctx["s4_landmarks"]["hands"]:
        if h["size"] >= settings.hand_min_px:
            per_shot.setdefault(h["shot"], []).append(h)
    items = []
    for hs in per_shot.values():
        items += sorted(hs, key=lambda h: -h["size"] * h["score"])[: settings.hands_per_shot]
    crops = [full_crop(ctx, h["t"], h["bbox"], 0.4) for h in items]
    out = []
    for h, v in grid_check(ctx, items, crops, "hands_grid", "hands"):
        ctximg = images.grab(ctx.video, h["t"])
        img = images.save(images.tile_row([full_crop(ctx, h["t"], h["bbox"], 0.5), ctximg], ["hand", "frame"],
                                          height=512), ev_dir(ctx) / f"hand_{h['frame']}.jpg")  # fmt: skip
        out.append(Candidate(t=h["t"], category="Visual defect", subtype="hands", detector="hands_vlm",
                             score=round(0.4 + 0.5 * float(v["confidence"]), 3),
                             claim=f"Malformed hand: {v['problem']}", images=[img], shots=[h["shot"]]))  # fmt: skip
    return out


def face_defects(ctx) -> list[Candidate]:
    F = faces(ctx)
    items = [F[tr["worst_face"]] for tr in ctx["s3_faces"]["tracks"] if len(tr["faces"]) >= 2]
    items = [f for f in items if f["bbox"][2] - f["bbox"][0] >= 64 and f["score"] < settings.face_check_max_score]
    crops = [full_crop(ctx, f["t"], f["bbox"], 0.25) for f in items]
    out = []
    for f, v in grid_check(ctx, items, crops, "faces_grid", "faces"):
        img = images.save(full_crop(ctx, f["t"], f["bbox"], 0.6), ev_dir(ctx) / f"face_{f['i']}.jpg")
        out.append(Candidate(t=f["t"], category="Visual defect", subtype="face_distortion", detector="faces_vlm",
                             score=round(0.4 + 0.5 * float(v["confidence"]), 3),
                             claim=f"Distorted face: {v['problem']}", images=[img], shots=[f["shot"]]))  # fmt: skip
    return out


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where mask is True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0], strict=True))


def glitches(ctx) -> list[Candidate]:
    """Spikes in frame difference vs. a local baseline. AI video often repeats frames (diff ≈ 0 between real
    motion steps), so duplicates are dropped before computing the baseline."""
    mad = np.load(ctx.dirs["s6_signals"] / "mad.npy")
    fps = ctx["s6_signals"]["video_fps"]
    out = []
    for s in ctx["s1_shots"]["shots"]:
        a, b = int(s["start"] * fps) + 2, int(s["end"] * fps) - 3  # skip frames around the cuts
        if b - a < 12:
            continue
        x = mad[a:b]
        idx = np.where(x >= 0.5)[0]  # non-duplicate transitions
        if len(idx) >= 8:
            v = x[idx]
            # baseline from neighbours *outside* ±3 transitions, so a multi-frame glitch can't raise its own baseline
            base = np.array([np.median(np.concatenate([v[max(0, k - 10) : max(0, k - 3)], v[k + 4 : k + 11]]) if len(v) > 8 else v)
                             for k in range(len(v))])  # fmt: skip
            spread = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 0.5
            z = (v - base) / spread
            flag = (z > settings.glitch_z) & (v > 2.2 * (base + 1)) & (v > 6)
            for r0, r1 in runs(flag):
                if r1 - r0 > settings.glitch_max_frames:
                    continue
                f0, f1 = a + int(idx[r0]), a + int(idx[r1 - 1]) + 1  # first/last frame of the odd run
                fi = f0 + 1
                strip = [images.grab(ctx.video, (f0 - 1) / fps), images.grab(ctx.video, fi / fps),
                         images.grab(ctx.video, (f1 + 2) / fps)]  # clean frames before/after the whole run
                img = images.save(images.tile_row(strip, ["before", "suspect", "after"], height=480),
                                  ev_dir(ctx) / f"glitch_{fi}.jpg")  # fmt: skip
                zmax = float(z[r0:r1].max())
                out.append(Candidate(t=fi / fps, category="Visual defect", subtype="glitch", detector="frame_diff",
                                     score=float(np.clip(0.3 + zmax / 40, 0.3, 0.9)),
                                     claim="A sudden rendering glitch (corrupted or jumping frame) inside the shot.",
                                     images=[img], numbers={"z": round(zmax, 1)}, shots=[s["idx"]]))  # fmt: skip
        moving = float(np.median(x[idx])) if len(idx) else 0.0
        if moving > 1.0:  # the shot is moving overall → a long run of identical frames is a freeze
            for r0, r1 in runs(x < 0.25):
                n = int(r1 - r0)
                if n < settings.freeze_min_frames or r0 < 0.5 * fps or len(x) - r1 < 0.5 * fps:
                    continue  # holds at the start/end of a shot are normal editing
                out.append(Candidate(t=(a + r0) / fps, category="Visual defect", subtype="glitch", detector="freeze",
                                     score=float(np.clip(0.5 + n / 40, 0.5, 0.95)),
                                     claim=f"The picture freezes for {n / fps:.1f}s in the middle of a moving shot.",
                                     numbers={"frozen_frames": n}, shots=[s["idx"]], skip_vlm=n >= 10))  # fmt: skip
    return out


def gibberish(text: str, lang: str) -> float:
    words = [w for w in re.findall(r"[^\W\d_]+", text) if len(w) >= 3]
    if not words:
        return 0.0
    return sum(zipf_frequency(w.lower(), lang) < 1.5 for w in words) / len(words)


def text(ctx) -> list[Candidate]:
    lang = ctx["s2_speech"].get("language") or "en"
    items = ctx["s7_ocr"]["items"]
    # captions = text in the lower part of the frame that recurs in many seconds → compared to speech, not judged here
    low = [i for i in items if i["y"] > 0.62]
    caption_like = len({i["frame"] for i in low}) >= 0.3 * max(1, len({i["frame"] for i in items}))
    words = [(w["start"], w["end"], re.sub(r"\W", "", w["w"].lower())) for s in ctx["s2_speech"]["segments"] for w in s["words"]]

    def spoken(it) -> bool:  # burned-in subtitle: most of its words are being said within ±3 s
        toks = [re.sub(r"\W", "", t.lower()) for t in it["text"].split()]
        toks = [t for t in toks if len(t) >= 3]
        near = {w for a, b, w in words if a - 3 <= it["t"] <= b + 3}
        return bool(toks) and sum(t in near for t in toks) / len(toks) >= 0.5

    best: dict[int, tuple[float, dict]] = {}
    for it in items:
        if spoken(it):
            continue
        if it["area"] < settings.ocr_min_area or (caption_like and it["y"] > 0.62):
            continue
        if sum(ch.isalpha() for ch in it["text"]) < 3:
            continue  # OCR "text" in textures, eyes, patterns
        g = gibberish(it["text"], lang)
        bad = max(g, 1 - it["conf"] if it["conf"] < settings.ocr_min_conf else 0)
        if bad >= settings.gibberish_ratio or it["conf"] < settings.ocr_min_conf:
            if bad > best.get(it["shot"], (-1, None))[0]:
                best[it["shot"]] = (bad, it | {"gib": g})
    out = []
    for bad, it in best.values():
        c = full_crop(ctx, it["t"], it["bbox"], 0.6)
        c = cv2.resize(c, None, fx=max(1.0, 480 / c.shape[1]), fy=max(1.0, 480 / c.shape[1]), interpolation=cv2.INTER_CUBIC)
        img = images.save(c, ev_dir(ctx) / f"text_{it['frame']}.jpg")  # upscaled: the VLM can't judge 200-px text
        out.append(Candidate(t=it["t"], category="Visual defect", subtype="text", detector="ocr",
                             score=float(np.clip(0.3 + bad / 2, 0.3, 0.8)),
                             claim=f"On-screen text is garbled or illegible (OCR read: \"{it['text'][:40]}\").",
                             images=[img], numbers={"ocr_conf": it["conf"], "gibberish": round(it["gib"], 2)},
                             shots=[it["shot"]]))  # fmt: skip
    return out


def lip_sync(ctx) -> list[Candidate]:
    out = []
    for s in ctx["s9_lipsync"]["segments"]:
        if (s["corr"] < settings.lipsync_min_corr or abs(s["lag"]) < settings.lipsync_min_lag or s["corr"] - s["corr0"] < 0.1
                or s["end"] - s["start"] < 2.5):  # short lines give chance correlations (narration over a silent face)
            continue
        late = "after" if s["lag"] > 0 else "before"
        out.append(Candidate(t=s["start"], category="Visual defect", subtype="lip_sync", detector="mouth_xcorr",
                             score=float(np.clip(0.4 + s["corr"] / 2, 0.4, 0.9)),
                             claim=f"Lip-sync is off: the voice lands about {abs(s['lag']) * 1000:.0f} ms {late} the mouth movement.",
                             numbers={"lag_s": s["lag"], "corr": s["corr"]}, shots=[s["shot"]], skip_vlm=True))  # fmt: skip
    return out


def detect(ctx) -> list[Candidate]:
    return hands(ctx) + face_defects(ctx) + glitches(ctx) + text(ctx) + lip_sync(ctx)
