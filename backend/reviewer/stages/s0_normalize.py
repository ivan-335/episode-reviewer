"""S0: validate, normalise to H.264 CFR, extract 16 kHz wav and 4 fps analysis frames."""

from reviewer.config import settings
from reviewer.media import ffmpeg

NAME, VERSION = "s0_normalize", "1"


def validate(info: dict) -> None:
    if not settings.min_duration <= info["duration"] <= settings.max_duration:
        raise ffmpeg.MediaError(
            f"duration {info['duration']:.0f}s outside {settings.min_duration:.0f}–{settings.max_duration:.0f}s")
    if info["width"] < 64 or info["height"] < 64:
        raise ffmpeg.MediaError("video too small")


def run(ctx, out):
    info = ffmpeg.probe(ctx.src)
    validate(info)
    ffmpeg.normalize(ctx.src, out / "video.mp4", info["fps"] or 25)
    norm = ffmpeg.probe(out / "video.mp4")
    ffmpeg.extract_wav(out / "video.mp4", out / "audio16k.wav")
    n = ffmpeg.extract_frames(out / "video.mp4", out / "frames", settings.analysis_fps, settings.analysis_short_side)
    return {"duration": norm["duration"], "width": norm["width"], "height": norm["height"], "fps": norm["fps"],
            "source_has_audio": info["has_audio"], "frames": n, "frame_fps": settings.analysis_fps}
