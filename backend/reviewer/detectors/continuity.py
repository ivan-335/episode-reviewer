"""Continuity at cuts: VLM pair-check findings (S8) + numeric background-colour jump (S5)."""

import numpy as np

from reviewer.config import settings
from reviewer.models import Candidate

CHARACTER_ASPECTS = {"face", "hair", "outfit"}


def detect(ctx) -> list[Candidate]:
    cuts, edges = ctx["s8_pairs"]["cuts"], ctx["s5_appearance"]["edges"]
    out = []
    for c in cuts:
        if not c["same_scene"]:
            continue
        for it in c["issues"]:
            conf = float(it.get("confidence", 0))
            if conf < settings.pair_min_conf or not it.get("what"):
                continue
            cat = "Character consistency" if it["aspect"] in CHARACTER_ASPECTS else "Continuity"
            out.append(Candidate(t=c["t"], category=cat, subtype=it["aspect"], detector="pair_vlm",
                                 score=round(0.4 + 0.5 * conf, 3), claim=it["what"], images=[c["image"]],
                                 shots=[c["a"], c["b"]]))  # fmt: skip
        a, b = np.array(edges[c["a"]]["last"][:3]), np.array(edges[c["b"]]["first"][:3])
        de = float(np.linalg.norm(a - b))
        if de >= settings.lighting_de:
            warmer = "warmer" if b[2] > a[2] else "cooler"
            brighter = "brighter" if b[0] > a[0] else "darker"
            out.append(Candidate(
                t=c["t"], category="Continuity", subtype="lighting", detector="lighting_lab",
                score=float(np.clip(0.3 + (de - settings.lighting_de) / 30, 0.3, 0.85)),
                claim=f"Lighting jumps across the cut within the same scene: the image gets {brighter} and {warmer}.",
                images=[c["image"]], numbers={"delta_e": round(de, 1)}, shots=[c["a"], c["b"]]))  # fmt: skip
    return out
