"""Helpers shared by detectors: evidence dir, full-res crops of analysis-frame boxes, scene lookups."""

import json
from functools import cache

import numpy as np

from reviewer.config import settings
from reviewer.media import images


def ev_dir(ctx):
    d = ctx.root / "evidence"
    d.mkdir(parents=True, exist_ok=True)
    return d


def scale(ctx) -> float:
    """Full-res pixels per analysis-frame pixel."""
    s0 = ctx["s0_normalize"]
    return min(s0["width"], s0["height"]) / settings.analysis_short_side


def full_crop(ctx, t: float, box, margin: float = 0.3, up: float = 0.0) -> np.ndarray:
    k = scale(ctx)
    return images.crop(images.grab(ctx.video, t), [v * k for v in box], margin=margin, up=up)


@cache
def _faces(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def faces(ctx) -> list[dict]:
    return _faces(str(ctx.dirs["s3_faces"] / "faces.json"))


def scene_of(ctx, shot: int) -> int:
    return ctx["s8_pairs"]["scene_of_shot"][shot]


def cut_into(ctx, shot: int) -> dict | None:
    """The cut that starts `shot` (None for the first shot)."""
    cuts = ctx["s8_pairs"]["cuts"]
    return cuts[shot - 1] if 0 < shot <= len(cuts) else None
