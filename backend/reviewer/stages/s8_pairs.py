"""S8: VLM continuity check at cuts — A.last | B.first side by side. Also gives scene grouping.

Each VLM image call costs ~12 s on a GTX 1660, so cuts that clearly change scene (low DINOv2 similarity
and no shared character) are marked as scene changes without asking the VLM.
"""

import cv2
import numpy as np

from reviewer.config import settings
from reviewer.media import images
from reviewer.vlm import client

NAME, VERSION = "s8_pairs", "3"
SCHEMA = {
    "type": "object",
    "properties": {
        "same_scene": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "object", "properties": {
            "aspect": {"type": "string", "enum": ["props", "location", "lighting", "time_of_day"]},
            "what": {"type": "string"}, "confidence": {"type": "number"}},
            "required": ["aspect", "what", "confidence"]}},
    },
    "required": ["same_scene", "issues"],
}  # fmt: skip


def pair_image(shots: list[dict], i: int):
    a, b = cv2.imread(shots[i]["keyframes"]["last"]), cv2.imread(shots[i + 1]["keyframes"]["first"])
    return images.tile_row([a, b], ["A", "B"], height=640)


def run(ctx, out):
    shots = ctx["s1_shots"]["shots"]
    E = np.load(ctx.dirs["s5_appearance"] / "edge_frames.npy")
    chars: dict[int, set] = {}
    for tr in ctx["s3_faces"]["tracks"]:
        chars.setdefault(tr["shot"], set()).add(tr["char"])
    cuts = []
    for i in range(len(shots) - 1):
        sim = float(E[i, 1] @ E[i + 1, 0])
        shared = bool(chars.get(i, set()) & chars.get(i + 1, set()))
        cut = {"a": i, "b": i + 1, "t": shots[i + 1]["start"], "sim": round(sim, 3), "shared_char": shared,
               "image": None, "same_scene": False, "issues": [], "asked": False}  # fmt: skip
        if sim >= settings.scene_sim or shared:
            img = pair_image(shots, i)
            cut["image"] = images.save(img, out / f"cut_{i:03d}.jpg")
            r = client.ask('Answer JSON: {"same_scene": bool, "issues": [{"aspect": "props|location|lighting|time_of_day", '
                           '"what": "<one sentence: what changes from what to what>", "confidence": 0.0-1.0}]}', [img],
                           SCHEMA, system=client.prompt("pair_check"))  # fmt: skip
            cut |= {"same_scene": bool(r.get("same_scene", False)), "issues": r.get("issues", []), "asked": True}
        cuts.append(cut)
    scene, scenes = 0, [0]
    for c in cuts:
        scene += 0 if c["same_scene"] else 1
        scenes.append(scene)
    return {"cuts": cuts, "scene_of_shot": scenes[: len(shots)], "vlm_calls": sum(c["asked"] for c in cuts)}
