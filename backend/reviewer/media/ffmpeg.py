"""ffmpeg/ffprobe wrappers. Always argument lists, never shell strings."""

import json
import subprocess
from pathlib import Path

import numpy as np


class MediaError(ValueError):
    pass


def run(args: list[str], timeout: float = 1800) -> str:
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise MediaError(f"{args[0]} failed: {p.stderr[-500:]}")
    return p.stdout + p.stderr


def probe(path: Path) -> dict:
    """Return {duration, width, height, fps, has_audio}; raise MediaError if not a usable video."""
    try:
        out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], 60)
        info = json.loads(out[out.index("{") :])
    except (MediaError, ValueError) as e:
        raise MediaError("not a readable video file") from e
    video = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not video:
        raise MediaError("no video stream")
    v = video[0]
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    return {
        "duration": float(info.get("format", {}).get("duration") or v.get("duration") or 0),
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": float(num) / float(den) if float(den) else 0.0,
        "has_audio": any(s.get("codec_type") == "audio" for s in info["streams"]),
    }


def normalize(src: Path, dst: Path, fps: float) -> None:
    """H.264 CFR, long side <= 1920, yuv420p, AAC 48 kHz, faststart. Adds silent audio if none."""
    fps = min(30, max(1, round(fps)))
    info = probe(src)
    scale = "scale='if(gt(iw,ih),min(1920,iw),-2)':'if(gt(iw,ih),-2,min(1920,ih))'"
    args = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if not info["has_audio"]:
        args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-shortest"]
    args += [
        "-map", "0:v:0", "-map", "0:a:0" if info["has_audio"] else "1:a:0",
        "-vf", f"{scale},fps={fps},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-ar", "48000", "-b:a", "160k", "-movflags", "+faststart", str(dst),
    ]  # fmt: skip
    run(args)


def extract_wav(src: Path, dst: Path, rate: int = 16000) -> None:
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(rate), str(dst)])


def extract_frames(src: Path, out_dir: Path, fps: float, short_side: int) -> int:
    """Frame i is at t = i / fps. Returns frame count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = f"scale='if(gt(iw,ih),-2,{short_side})':'if(gt(iw,ih),{short_side},-2)'"
    # round=up → frame i is exactly t = i/fps (round=down is one frame late)
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", f"fps={fps}:round=up,{scale}",
         "-q:v", "3", "-start_number", "0", str(out_dir / "%05d.jpg")])  # fmt: skip
    return len(list(out_dir.glob("*.jpg")))


def gray_frames(src: Path, width: int = 270) -> tuple[np.ndarray, float]:
    """All frames at native fps as small grayscale uint8 array (N, H, W). For glitch/freeze signals."""
    info = probe(src)
    h = int(round(info["height"] * width / info["width"] / 2) * 2)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-vf", f"scale={width}:{h},format=gray", "-f", "rawvideo", "-"],
        capture_output=True, timeout=1800, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, h, width), info["fps"]


def momentary_loudness(src: Path) -> np.ndarray:
    """EBU R128 momentary loudness at 10 Hz → array of (t, M LUFS)."""
    out = run(["ffmpeg", "-v", "info", "-nostats", "-i", str(src), "-vn", "-af", "ebur128=peak=none", "-f", "null", "-"])
    rows = []
    for line in out.splitlines():
        if "Parsed_ebur128" in line and " t:" in line and " M:" in line:
            try:
                t = float(line.split(" t:")[1].split()[0])
                m = float(line.split(" M:")[1].split()[0])
                rows.append((t, m))
            except (IndexError, ValueError):
                continue
    return np.array(rows, dtype=np.float32).reshape(-1, 2)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path)) as w:
        rate = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return data, rate
