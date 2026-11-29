import random

import numpy as np

from reviewer.detectors.visual import runs
from reviewer.eval.inject import plan
from reviewer.models import Candidate
from reviewer.verify import merge, questions, severity


def cand(t, cat="Visual defect", sub="glitch", score=0.5, det="a", imgs=(), skip=False):
    return Candidate(t=t, category=cat, subtype=sub, detector=det, score=score, claim=det, images=list(imgs),
                     skip_vlm=skip)  # fmt: skip


def test_merge_same_category_within_window():
    out = merge([cand(10.0, det="a", score=0.4, imgs=["x"]), cand(10.6, det="b", score=0.7, imgs=["y"]),
                 cand(10.5, cat="Audio", sub="volume_jump", det="c"), cand(20, det="d")])  # fmt: skip
    vis = [c for c in out if c.category == "Visual defect"]
    assert len(vis) == 2 and len(out) == 3  # different subtypes are not merged (see merge docstring)
    m = vis[0]
    assert m.detector == "b+a" and m.images == ["y", "x"] and m.t == 10.0 and abs(m.score - 0.76) < 1e-9


def test_every_vlm_checked_subtype_has_a_question():
    q = questions()
    emitted = {"face", "age", "hair", "outfit", "props", "location", "lighting", "time_of_day", "hands",
               "face_distortion", "glitch", "text", "missing_voice"}  # fmt: skip
    assert emitted <= set(q), emitted - set(q)
    assert all("q1" in v and "q2" in v for v in q.values())


def test_severity_rules_override_vlm():
    assert severity(cand(1, sub="face"), "minor") == "critical"
    assert severity(cand(1, sub="lighting"), "critical") == "minor"
    assert severity(Candidate(t=1, category="Audio", subtype="volume_jump", detector="x", score=1, claim="",
                              numbers={"delta_lu": -13}), "minor") == "critical"  # fmt: skip


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert runs(np.zeros(3, bool)) == []


def test_injector_plan_spacing():
    shots = [{"idx": i, "start": i * 3.0, "end": i * 3.0 + 3.0} for i in range(20)]
    segs = [{"start": i * 4.0 + 0.5, "end": i * 4.0 + 3.0} for i in range(15)]
    for seed in range(20):
        p = plan(shots, segs, 60.0, random.Random(seed), 3)
        ts = [d["t"] for d in p]
        assert len(p) == 3 and all(b - a >= 3 for a, b in zip(ts, ts[1:], strict=False))


def test_lipsync_lag_recovers_shift():
    from reviewer.stages.s9_lipsync import best_lag

    fps = 25
    rng = np.random.default_rng(0)
    mouth = np.convolve(rng.random(200), np.ones(4) / 4, mode="same")
    env = np.roll(mouth, 8)  # audio 8 frames (0.32 s) after the mouth
    lag, c, c0 = best_lag(mouth, env, fps)
    assert abs(lag - 0.32) < 1e-9 and c > 0.9 and c0 < c
