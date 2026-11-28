"""Download every model the pipeline needs (run at container build so runtime needs no network)."""

from reviewer.config import settings


def main() -> None:
    from faster_whisper import WhisperModel
    from insightface.app import FaceAnalysis
    from rapidocr import RapidOCR
    from transformers import AutoImageProcessor, AutoModel

    from reviewer.stages.s4_landmarks import MODELS, model_path

    for name in MODELS:
        model_path(name)
    FaceAnalysis(name="buffalo_l", root=str(settings.models_dir / "insightface"), providers=["CPUExecutionProvider"])
    AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    AutoModel.from_pretrained("facebook/dinov2-small")
    WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    RapidOCR()
    print("models ready")


if __name__ == "__main__":
    main()
