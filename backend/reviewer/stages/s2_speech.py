"""S2: faster-whisper ASR with word timestamps + Silero VAD speech regions."""

from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

from reviewer.config import settings
from reviewer.media.ffmpeg import read_wav

NAME, VERSION = "s2_speech", "1"


def run(ctx, out):
    wav = ctx.dirs["s0_normalize"] / "audio16k.wav"
    audio, _ = read_wav(wav)  # faster_whisper.decode_audio breaks on current PyAV
    vad = [{"start": round(r["start"] / 16000, 3), "end": round(r["end"] / 16000, 3)}
           for r in get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300))]
    try:
        model = WhisperModel(settings.whisper_model, device="cuda", compute_type="int8_float16")
    except Exception:  # no CUDA → CPU
        model = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    segs, info = model.transcribe(audio, word_timestamps=True, vad_filter=True, beam_size=5)
    segments = [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
                 "words": [{"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                            "p": round(w.probability, 3)} for w in (s.words or [])]}
                for s in segs]
    del model
    return {"language": info.language, "segments": segments, "vad": vad}
