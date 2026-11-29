"""All settings and thresholds in one place. Override any via env var REVIEWER_<NAME>."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REVIEWER_", env_file=REPO / ".env", extra="ignore")

    data_dir: Path = REPO / "data"
    models_dir: Path = REPO / "data" / "models"  # baked into the container image at build time
    demo_mode: bool = False  # disables /docs, enables rate limit

    # --- VLM ---
    vlm_backend: str = "ollama"  # ollama | gemini
    vlm_model: str = "qwen3-vl:4b-instruct"
    ollama_url: str = "http://127.0.0.1:11434"
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    vlm_max_side: int = 768
    vlm_timeout: float = 180.0

    # --- S0 normalize / upload ---
    max_upload_mb: int = 500
    min_duration: float = 5.0
    max_duration: float = 600.0
    analysis_fps: float = 4.0
    analysis_short_side: int = 540

    # --- S1 shots ---
    shot_adaptive_threshold: float = 3.0
    shot_min_len: float = 0.4
    shot_content_threshold: float = 27.0
    cut_same_sim: float = 0.82  # DINOv2 sim across a detected cut above this → not a real cut

    # --- S2 speech ---
    whisper_model: str = "small"

    # --- S3 faces ---
    face_min_px: int = 48
    face_min_score: float = 0.6
    track_sim: float = 0.5
    char_cluster_dist: float = 0.55  # cosine distance cut for character clustering
    gray_band: tuple[float, float] = (0.15, 0.5)  # sim range: maybe same character, different face
    gray_band_cross_scene: float = 1.01  # off: the 4b VLM confirms "different person" for any two characters (v7-v8 eval)
    face_drift_sim: float = 0.4
    face_morph_sim: float = 0.35  # min pairwise sim inside one track

    # --- appearance ---
    hair_sim: float = 0.6
    torso_sim: float = 0.55
    skin_light_de: float = 15.0  # same character's face-centre Lab ΔE between nearby shots
    lighting_de: float = 14.0  # Lab ΔE of background mean across a same-scene cut
    pair_min_conf: float = 0.5
    scene_sim: float = 0.35  # DINOv2 sim across a cut below this (and no shared character) → new scene, no VLM call

    # --- visual ---
    hand_min_px: int = 80  # in analysis-frame px (540 short side)
    face_check_max_score: float = 0.75  # only faces the detector itself was unsure of go to the VLM grid
    hands_per_shot: int = 1
    glitch_z: float = 5.0
    glitch_max_frames: int = 6
    freeze_min_frames: int = 8
    ocr_min_conf: float = 0.6
    ocr_min_area: float = 0.002
    gibberish_ratio: float = 0.5
    lipsync_min_corr: float = 0.6  # confident mouth↔voice correlation peak…
    lipsync_min_lag: float = 0.2  # …at an offset at least this large (s)

    # --- audio ---
    volume_jump_lu: float = 8.0
    cut_silence_db: float = -50.0

    # --- verifier ---
    merge_window: float = 1.0
    keep_score: float = 0.35
    max_issues: int = 25


settings = Settings()
