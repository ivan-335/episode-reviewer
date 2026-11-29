"""Continuity at cuts: VLM pair-check findings (S8) + numeric background-colour jump (S5)."""

import numpy as np

from reviewer.config import settings
from reviewer.detectors.common import ev_dir, faces, full_crop
from reviewer.media import images
from reviewer.models import Candidate

CHARACTER_ASPECTS = {"face", "hair", "outfit"}


def sandwiched(edges: list[dict], i: int) -> bool:
    """Shot i is graded differently from both neighbours while the neighbours match each other."""
    if i <= 0 or i >= len(edges) - 1:
        return False
    lab = lambda e: np.array(e[:3])  # noqa: E731
    d_in = np.linalg.norm(lab(edges[i - 1]["last"]) - lab(edges[i]["first"]))
    d_out = np.linalg.norm(lab(edges[i]["last"]) - lab(edges[i + 1]["first"]))
    d_skip = np.linalg.norm(lab(edges[i - 1]["last"]) - lab(edges[i + 1]["first"]))
    return bool(min(d_in, d_out) >= settings.lighting_de and d_skip < settings.lighting_de / 2)


def detect(ctx) -> list[Candidate]:
    cuts, edges = ctx["s8_pairs"]["cuts"], ctx["s5_appearance"]["edges"]
    out = []
    for c in cuts:
        for it in c["issues"] if c["same_scene"] else []:
            conf = float(it.get("confidence", 0))
            if conf < settings.pair_min_conf or not it.get("what") or it.get("aspect") == "lighting":
                continue  # VLM lighting judgements were coin flips in eval; lighting is measured instead
            cat = "Character consistency" if it["aspect"] in CHARACTER_ASPECTS else "Continuity"
            out.append(Candidate(t=c["t"], category=cat, subtype=it["aspect"], detector="pair_vlm",
                                 score=round(0.4 + 0.5 * conf, 3), claim=it["what"], images=[c["image"]],
                                 shots=[c["a"], c["b"]]))  # fmt: skip
        a, b = np.array(edges[c["a"]]["last"][:3]), np.array(edges[c["b"]]["first"][:3])
        de = float(np.linalg.norm(a - b))
        sandwich = sandwiched(edges, c["b"])
        if de >= settings.lighting_de and ((c["same_scene"] and c["sim"] >= 0.5) or sandwich):
            if c["image"] is None:  # cut the VLM wasn't asked about → make the A|B evidence now
                from reviewer.stages.s8_pairs import pair_image

                c["image"] = images.save(pair_image(ctx["s1_shots"]["shots"], c["a"]), ev_dir(ctx) / f"cut_{c['a']:03d}.jpg")
            warmer = "warmer" if b[2] > a[2] else "cooler"
            brighter = "brighter" if b[0] > a[0] else "darker"
            out.append(Candidate(
                t=c["t"], category="Continuity", subtype="lighting", detector="lighting_lab",
                score=float(np.clip(0.3 + (de - settings.lighting_de) / 30, 0.3, 0.85)),
                claim=f"Lighting jumps across the cut within the same scene: the image gets {brighter} and {warmer}.",
                images=[c["image"]], numbers={"delta_e": round(de, 1)}, shots=[c["a"], c["b"]], skip_vlm=sandwich))  # fmt: skip
    return out


def skin_lighting(ctx) -> list[Candidate]:
    """The same character's skin colour jumps between nearby shots → the lighting changed. Robust to the
    background changing with the camera angle (shot/reverse-shot), which fools the background-colour rule."""
    tracks, skin = ctx["s3_faces"]["tracks"], np.array(ctx["s5_appearance"]["skin"])
    shots, F = ctx["s1_shots"]["shots"], faces(ctx)
    out = []
    for c in ctx["s3_faces"]["characters"]:
        seq = sorted([i for i in c["tracks"] if tracks[i]["frontal"] >= 2], key=lambda i: tracks[i]["start"])
        for a, b in zip(seq, seq[1:], strict=False):
            ta, tb = tracks[a], tracks[b]
            if ta["shot"] == tb["shot"] or tb["shot"] - ta["shot"] > 2 or tb["start"] - ta["end"] > 6:
                continue
            d = skin[b] - skin[a]
            de = float(np.linalg.norm(d))
            if de < settings.skin_light_de:
                continue
            fa, fb = F[ta["best_face"]], F[tb["best_face"]]
            img = images.save(images.tile_row([full_crop(ctx, fa["t"], fa["bbox"], 0.6), full_crop(ctx, fb["t"], fb["bbox"], 0.6)],
                                              ["before", "after"], height=384), ev_dir(ctx) / f"skin_{a}_{b}.jpg")  # fmt: skip
            tone = ("brighter" if d[0] > 0 else "darker") + (", warmer" if d[2] > 4 else ", cooler" if d[2] < -4 else "")
            out.append(Candidate(t=shots[tb["shot"]]["start"], category="Continuity", subtype="lighting", detector="skin_lab",
                                 score=float(np.clip(0.45 + (de - settings.skin_light_de) / 40, 0.45, 0.85)),
                                 claim=f"The light on the character's face changes across the cut ({tone}).",
                                 images=[img], numbers={"skin_delta_e": round(de, 1)}, shots=[ta["shot"], tb["shot"]],
                                 skip_vlm=de >= 22))  # fmt: skip
    return out

