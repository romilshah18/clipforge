from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All knobs in one place. Override with CLIPFORGE_* env vars or a .env file."""

    model_config = SettingsConfigDict(env_prefix="CLIPFORGE_", env_file=".env", extra="ignore")

    workdir: Path = Path(".clipforge")

    # Transcription
    whisper_model: str = "large-v3"
    whisper_device: str = "auto"
    whisper_compute_type: str = "auto"

    # Candidate windows
    min_clip_seconds: float = 20.0
    max_clip_seconds: float = 59.0
    pause_split_seconds: float = 0.8

    # Selection
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"
    max_candidates_per_call: int = 120
    num_clips: int = 5
    min_gap_seconds: float = 5.0

    # Render
    out_width: int = 1080
    out_height: int = 1920
    crf: int = 20
    preset: str = "medium"
    face_sample_fps: float = 4.0
    crop_smoothing: float = 0.85
    caption_font: str = "Inter"
    caption_font_size: int = 78
    caption_words_per_line: int = 3
