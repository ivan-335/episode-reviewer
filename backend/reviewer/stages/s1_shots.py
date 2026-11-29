"""S1: shot boundaries + full-res keyframes (first+3, mid, last-3 frames).

Cut candidates = union of PySceneDetect Adaptive + Content detectors (each misses cuts the other finds);
then a cut is dropped if the frames just before/after it are near-identical in DINOv2 space. AI video often
has duplicated frames (diff 0 between real motion), which makes both detectors fire on plain motion.
"""

import numpy as np
from scenedetect import AdaptiveDetector, ContentDetector, detect

from reviewer.config import settings
from reviewer.media import images
from reviewer.media.dino import embedder

NAME, VERSION = "s1_shots", "4"


def run(ctx, out):
    s0 = ctx["s0_normalize"]
    fps, dur = s0["fps"], s0["duration"]
    min_len = max(2, int(settings.shot_min_len * fps))
    raw = sorted(
        a.get_seconds()
        for det in (AdaptiveDetector(adaptive_threshold=settings.shot_adaptive_threshold, min_scene_len=min_len),
                    ContentDetector(threshold=settings.shot_content_threshold, min_scene_len=min_len))
        for a, _ in detect(str(ctx.video), det)[1:]
    )  # fmt: skip
    cuts: list[float] = []
    for t in raw:
        if not cuts or t - cuts[-1] > 0.25:
            cuts.append(t)
    dropped = []
    if cuts:
        embed = embedder()
        # a real cut differs both close to it (±0.1 s, rules out motion) and further away (±0.25 s, rules out a
        # 2–4 frame glitch that only *looks* like a cut) → keep the more similar of the two pairs
        E = embed([images.grab(ctx.video, t + d) for t in cuts for d in (-0.1, 0.1, -0.25, 0.25)]).reshape(len(cuts), 4, -1)
        sims = np.maximum((E[:, 0] * E[:, 1]).sum(1), (E[:, 2] * E[:, 3]).sum(1))
        dropped = [round(t, 3) for t, s in zip(cuts, sims, strict=True) if s >= settings.cut_same_sim]
        cuts = [t for t, s in zip(cuts, sims, strict=True) if s < settings.cut_same_sim]
        del embed
    bounds = list(zip([0.0, *cuts], [*cuts, dur], strict=True))
    shots = []
    for i, (a, b) in enumerate(bounds):
        pad = min(3 / fps, (b - a) / 4)
        kf = {}
        for name, t in (("first", a + pad), ("mid", (a + b) / 2), ("last", b - pad)):
            kf[name] = images.save(images.grab(ctx.video, t), out / f"{i:03d}_{name}.jpg", max_side=1920)
        shots.append({"idx": i, "start": round(a, 3), "end": round(b, 3), "keyframes": kf})
    return {"shots": shots, "dropped_cuts": dropped}


def shot_at(shots: list[dict], t: float) -> int:
    for s in shots:
        if s["start"] <= t < s["end"]:
            return s["idx"]
    return shots[-1]["idx"] if shots and t >= shots[-1]["start"] else 0
