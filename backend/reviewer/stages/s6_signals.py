"""S6: cheap numeric signals — frame-difference series (native fps), EBU R128 loudness, 10 ms RMS."""

import numpy as np

from reviewer.media import ffmpeg

NAME, VERSION = "s6_signals", "1"


def run(ctx, out):
    g, fps = ffmpeg.gray_frames(ctx.video)
    g = g.astype(np.int16)
    mad = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2)) if len(g) > 1 else np.zeros(0)
    np.save(out / "mad.npy", mad.astype(np.float32))  # mad[i] = diff between frame i and i+1
    np.save(out / "loudness.npy", ffmpeg.momentary_loudness(ctx.video))
    wav, rate = ffmpeg.read_wav(ctx.dirs["s0_normalize"] / "audio16k.wav")
    hop = rate // 100
    frames = wav[: len(wav) // hop * hop].reshape(-1, hop)
    rms_db = 20 * np.log10(np.sqrt((frames**2).mean(1)) + 1e-6)
    np.save(out / "rms_db.npy", rms_db.astype(np.float32))
    # sample-level discontinuities (clicks): |second difference| per 10 ms frame
    d2 = np.abs(np.diff(wav, 2))
    np.save(out / "click.npy", d2[: len(d2) // hop * hop].reshape(-1, hop).max(1).astype(np.float32))
    return {"video_fps": fps, "n_video_frames": int(len(g)), "audio_hop": 0.01}
