"""Character consistency: face identity drift / split, age jump, hair & outfit change within a scene.
Also emits face-morph (Visual defect) since it comes from the same tracks."""

import numpy as np

from reviewer.config import settings
from reviewer.detectors.common import ev_dir, faces, full_crop, scene_of
from reviewer.media import images
from reviewer.models import Candidate
from reviewer.stages.s5_appearance import hair_box, torso_box


def face_pair(ctx, fa: dict, fb: dict, name: str, labels=("before", "after")) -> str:
    a, b = full_crop(ctx, fa["t"], fa["bbox"], 0.35), full_crop(ctx, fb["t"], fb["bbox"], 0.35)
    return images.save(images.tile_row([a, b], list(labels), height=384), ev_dir(ctx) / name)


def detect(ctx) -> list[Candidate]:
    s3 = ctx["s3_faces"]
    tracks, chars = s3["tracks"], s3["characters"]
    if not tracks:
        return []
    F = faces(ctx)
    T = np.load(ctx.dirs["s3_faces"] / "track_emb.npy")
    E = np.load(ctx.dirs["s3_faces"] / "face_emb.npy")
    shots = ctx["s1_shots"]["shots"]
    out: list[Candidate] = []
    reliable = {i for i, tr in enumerate(tracks) if tr["frontal"] >= 2}  # profile / 1-frame tracks → no identity calls
    gender = {i: round(float(np.mean([F[k]["gender"] for k in tr["faces"]]))) for i, tr in enumerate(tracks)}

    def plausible_same(i: int, j: int) -> bool:  # a man and a woman, or 20 vs 50, are two characters, not a face swap
        return gender[i] == gender[j] and abs(tracks[i]["age"] - tracks[j]["age"]) < 15

    # 1. split: a small cluster that looks "almost" like a main character, appears near them, never with them
    C = np.array([c["centroid"] for c in chars], np.float32)
    for y in chars:
        for x in chars:
            if x["n_faces"] <= y["n_faces"] or x["id"] == y["id"]:
                continue
            sim = float(C[x["id"]] @ C[y["id"]])
            if not settings.gray_band[0] <= sim <= settings.gray_band[1]:
                continue
            x_frames = {f for i in x["tracks"] for f in tracks[i]["frames"]}
            if any(set(tracks[i]["frames"]) & x_frames for i in y["tracks"]):
                continue  # visible together → two different people
            for i in y["tracks"]:
                ty = tracks[i]
                if i not in reliable:
                    continue
                near = [j for j in x["tracks"] if j in reliable and plausible_same(i, j) and abs(tracks[j]["shot"] - ty["shot"]) <= 2
                        and scene_of(ctx, tracks[j]["shot"]) == scene_of(ctx, ty["shot"])]  # fmt: skip
                cross = not near
                if cross:
                    # across scenes (e.g. a montage) only in the upper band: different real people rarely score > 0.25
                    if sim < settings.gray_band_cross_scene:
                        continue
                    near = [j for j in x["tracks"] if j in reliable and plausible_same(i, j)]
                    if not near:
                        continue
                j = min(near, key=lambda j: abs(tracks[j]["shot"] - ty["shot"]))
                fa, fb = F[tracks[j]["best_face"]], F[ty["best_face"]]
                if fa["t"] > fb["t"]:
                    fa, fb = fb, fa
                t = shots[ty["shot"]]["start"]  # where the odd face appears
                out.append(Candidate(
                    t=t, category="Character consistency", subtype="face", detector="face_split",
                    score=float(np.clip((settings.gray_band[1] + 0.1 - sim) / 0.4, 0.3, 0.9)) * (0.8 if cross else 1.0),
                    claim="The same character's face looks like a different person between these shots.",
                    images=[face_pair(ctx, fa, fb, f"split_{x['id']}_{i}.jpg")], numbers={"face_sim": round(sim, 3)},
                    shots=sorted({tracks[j]["shot"], ty["shot"]})))  # fmt: skip

    # 2. drift inside a character: a track far from its character's other tracks (leave-one-out centroid)
    for c in chars:
        members = [i for i in c["tracks"] if i in reliable]
        if len(members) < 3:
            continue
        for i in members:
            others = [j for j in members if j != i]
            m = T[others].mean(0)
            sim = float(T[i] @ (m / (np.linalg.norm(m) + 1e-9)))
            age_gap = abs(tracks[i]["age"] - float(np.median([tracks[j]["age"] for j in others])))
            if sim >= settings.face_drift_sim and age_gap < 12:
                continue
            j = min(others, key=lambda j: abs(tracks[j]["shot"] - tracks[i]["shot"]))  # nearest other appearance
            fa, fb = F[tracks[j]["best_face"]], F[tracks[i]["best_face"]]
            if fa["t"] > fb["t"]:
                fa, fb = fb, fa
            sub, claim = ("age", f"The character looks about {age_gap:.0f} years older/younger than in nearby shots.") \
                if sim >= settings.face_drift_sim else \
                ("face", "The character's face changes noticeably compared with their other shots.")  # fmt: skip
            out.append(Candidate(
                t=shots[tracks[i]["shot"]]["start"], category="Character consistency", subtype=sub,
                detector="face_drift", score=float(np.clip(0.3 + (settings.face_drift_sim - sim) * 2 + age_gap / 40, 0.3, 0.9)),
                claim=claim, images=[face_pair(ctx, fa, fb, f"drift_{i}.jpg")],
                numbers={"face_sim": round(sim, 3), "age_gap": round(age_gap, 1)}, shots=[tracks[i]["shot"]]))  # fmt: skip

    # 3. morph: identity changes *inside* one continuous shot → visual defect
    for tr in tracks:
        # only clear, near-frontal faces: profile/occluded faces give low similarity without any morph
        idx = [i for i in tr["faces"] if abs(F[i]["yaw"]) < 30 and F[i]["score"] >= 0.7]
        if len(idx) < 3:
            continue
        S = E[idx] @ E[idx].T
        if float(S.min()) >= settings.face_morph_sim:
            continue
        a, b = np.unravel_index(np.argmin(S), S.shape)
        fa, fb = sorted((F[idx[a]], F[idx[b]]), key=lambda f: f["t"])
        out.append(Candidate(
            t=fb["t"], category="Visual defect", subtype="face_distortion", detector="face_morph",
            score=float(np.clip((settings.face_morph_sim + 0.1 - float(S.min())) * 2, 0.3, 0.9)),
            claim="The face morphs into a different-looking face within the same shot.",
            images=[face_pair(ctx, fa, fb, f"morph_{tr['id']}.jpg", ("earlier", "later"))],
            numbers={"min_sim": round(float(S.min()), 3)}, shots=[tr["shot"]]))  # fmt: skip

    out += appearance(ctx, tracks, chars, F, shots)
    return out


def person_box(b):
    h, t = hair_box(b), torso_box(b)
    return [min(h[0], t[0]), h[1], max(h[2], t[2]), t[3]]


def appearance(ctx, tracks, chars, F, shots) -> list[Candidate]:
    """Hair / outfit change between consecutive appearances of a character inside one scene."""
    H = np.load(ctx.dirs["s5_appearance"] / "hair.npy")
    O = np.load(ctx.dirs["s5_appearance"] / "torso.npy")  # noqa: E741
    s0 = ctx["s0_normalize"]
    fh = settings.analysis_short_side * max(s0["width"], s0["height"]) / min(s0["width"], s0["height"])
    fw = settings.analysis_short_side
    if s0["width"] > s0["height"]:
        fw, fh = fh, fw
    out = []

    def inside(box) -> float:  # share of the box that is inside the frame
        x1, y1, x2, y2 = box
        area = max(1e-6, (x2 - x1) * (y2 - y1))
        return max(0, min(x2, fw) - max(x1, 0)) * max(0, min(y2, fh) - max(y1, 0)) / area

    for c in chars:
        seq = sorted(c["tracks"], key=lambda i: tracks[i]["start"])
        for prev, cur in zip(seq, seq[1:], strict=False):
            ta, tb = tracks[prev], tracks[cur]
            if ta["shot"] == tb["shot"] or scene_of(ctx, ta["shot"]) != scene_of(ctx, tb["shot"]):
                continue
            fa, fb = F[ta["best_face"]], F[tb["best_face"]]
            for sub, M, boxf, thr in (("hair", H, hair_box, settings.hair_sim), ("outfit", O, torso_box, settings.torso_sim)):
                if min(inside(boxf(fa["bbox"])), inside(boxf(fb["bbox"]))) < 0.5:
                    continue  # region mostly out of frame (close-up) → can't compare
                sim = float(M[prev] @ M[cur])
                if sim >= thr:
                    continue
                a = full_crop(ctx, fa["t"], person_box(fa["bbox"]), 0.05)  # whole upper body: VLM must see who it is
                b = full_crop(ctx, fb["t"], person_box(fb["bbox"]), 0.05)
                img = images.save(images.tile_row([a, b], ["before", "after"], height=384),
                                  ev_dir(ctx) / f"{sub}_{prev}_{cur}.jpg")  # fmt: skip
                out.append(Candidate(
                    t=shots[tb["shot"]]["start"], category="Character consistency", subtype=sub,
                    detector=f"{sub}_dino", score=float(np.clip(0.3 + (thr - sim) * 2, 0.3, 0.85)),
                    claim=f"The character's {'hairstyle' if sub == 'hair' else 'clothing'} changes between shots of the same scene.",
                    images=[img], numbers={f"{sub}_sim": round(sim, 3)}, shots=[ta["shot"], tb["shot"]]))  # fmt: skip
    return out
