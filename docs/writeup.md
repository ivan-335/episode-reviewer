# Episode Reviewer — how it looks at video (1 page)

## Why "video → VLM + prompt" finds ~20%
A vision model given a whole episode (a) sees ~1 frame/s at low resolution, so hands, signs and eyes are a few
pixels; (b) never puts shot A next to shot B, so it cannot *compare* — and most strategist notes are comparisons
(a face, an outfit, a prop, the light changes across a cut); (c) has no memory of what each character looks
like; (d) guesses timecodes.

## What this system does instead
1. **Structure the episode.** Shots (PySceneDetect, with false cuts removed by DINOv2 similarity — AI video
   repeats frames, which fools cut detectors), speech (faster-whisper + VAD), face tracks per shot → characters
   (ArcFace embeddings, clustering that forbids two faces in one frame from merging), hands and mouths (MediaPipe),
   on-screen text (OCR), frame-difference and loudness signals.
2. **Measure with cheap detectors that output candidates at exact frames + evidence.** Identity drift/split of a
   character's face across shots, hair/outfit change of the *same character* within a scene (DINOv2 on crops),
   background colour jump across a same-scene cut, rendering glitches/freezes (duplicate-aware frame diff),
   garbled text (OCR confidence + dictionary), lip-sync offset (mouth aperture × voice envelope
   cross-correlation), loudness jumps, dropouts and clicks at cuts.
3. **Ask a small VLM narrow questions about prepared images**, never about the video: the two frames either side
   of a cut side by side ("same scene? did an object or the set change?"), grids of hand and face crops ("which
   tile is malformed?").
4. **Verify before writing a note.** Each candidate gets a *neutral two-question check* for its type
   (e.g. "is it the same person in both crops?" → "is the clothing different?"); the claim is never presented
   as fact, because a small VLM agrees with whatever it is told. Detector score × verifier confidence must pass a
   threshold; nearby candidates merge; max 25 notes. Timecodes always come from the detector (the frame), not the VLM.

**Cost & speed:** everything runs on one 6 GB consumer GPU (GTX 1660 Super) with `qwen3-vl:4b` via Ollama:
**$0 per review**, ~12 min for a 90 s episode with nothing cached: 2.3 min of computer vision, 43 VLM calls ≈ 9 min
(each image question costs ~12 s on this card; the same code with the Gemini free tier as backend is a config switch). Every
stage is cached per video, and every VLM call is cached, so re-tuning a threshold re-runs in seconds.

## Results (so far — the 3 strategist episodes are not in yet)
| | B0: whole video → same VLM + prompt | This system |
|---|---|---|
| Injected defects found (6 clips × 3, exact GT) | **0 / 18** (40 notes, 0 correct) | **13 / 18** (72 %), precision 42 % |
| Own notes on one AI drama (7 notes) | 1 / 7, 11 notes (precision 9 %) | 1 / 7, 1 note (precision 100 %) |
| Strategist notes found (3 examples) | __ | __ |
| Median timecode error of matches | – | 0.0 s (detector frame, not a VLM guess) |

Per category on the injected set: audio 8/8, visual (glitch/freeze) 2/4, lighting 3/6. B0 uses the same 4B model,
so the gap is the method, not the model. Precision on the AI clips is a lower bound: their unlabelled notes
may be real defects (the clean live-action control clips show the true false-positive floor).

## What didn't work
- Open-ended "list the differences between these two frames" on a 4B VLM: mostly framing/angle noise at 0.9
  confidence. Narrowing the question to objects/setting and moving faces/hair/outfit to identity-aware detectors fixed most of it.
- "Here is a claim — is it real?" verification: confirmation bias. Replaced by neutral two-question checks.
- The 8B VLM: spills to CPU on 6 GB (2× slower) and was *not* a better judge on our cases.
- Shot detectors on AI video (duplicate frames → 60 "cuts" in 90 s); torso crops picking up the person in front.

## What it still misses
On my own notes for one AI drama it finds 1 of 7. The six misses fall into three groups:
- **Face drift across scenes** (2 notes: a character looks like a different person in a flashback close-up, or
  older in a close-up). Within a scene, ArcFace catches it. Across scenes, the clustering joins the faces
  correctly, but the 4B VLM answers "different person" for *any* two characters, so a cross-scene split check
  found one of the two real notes and added false positives (v7: recall 2/7 instead of 1/7, injected precision 0.30 instead of 0.42). It is turned off.
  A stronger verifier (Gemini, or a larger local GPU) is the obvious next step.
- **Light and time of day across a cut** (2 notes: an overcast close-up between sunny shots; a street that turns
  to dusk). Colour statistics vary a lot between shot and reverse shot anyway, so a threshold tight enough to
  catch these fires on every cut. The 4B VLM's answer to "did the lighting change?" is a coin flip, so those claims are dropped.
  The skin-tone rule catches only large shifts on the same face.
- **Garbled background signs** (2 notes: the same sign twice). OCR on a small, angled sign returns little or
  no text, so there is nothing for the dictionary check to reject. Upscaling the crop for the VLM helped on the
  injected set, but not here.

Not built at all: wrong voice for a character (speaker embeddings), and story/pacing beyond the opening hook.
The story check deliberately writes at most one note, because the 4B model's story critique was mostly noise.
