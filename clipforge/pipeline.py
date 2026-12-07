from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path

from .captions import build_ass
from .config import Settings
from .download import download
from .llm import AnthropicLLM, StructuredLLM
from .models import Clip
from .reframe import crop_filter, track_faces
from .render import ffmpeg_cmd, run
from .segment import build_candidates
from .select import select_clips
from .transcribe import transcribe

log = logging.getLogger(__name__)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "clip"


def run_pipeline(
    url: str, settings: Settings, *, llm: StructuredLLM | None = None, captions: bool = True
) -> list[Path]:
    llm = llm or AnthropicLLM(settings.llm_model, settings.llm_effort)
    work = settings.workdir
    video, meta = download(url, work / "src")
    run_dir = work / meta["id"]
    run_dir.mkdir(parents=True, exist_ok=True)

    transcript = transcribe(
        video,
        run_dir / "transcript.json",
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        pause_split=settings.pause_split_seconds,
    )
    candidates = build_candidates(
        transcript.sentences, settings.min_clip_seconds, settings.max_clip_seconds
    )
    log.info("%d sentences -> %d candidates", len(transcript.sentences), len(candidates))

    clips = select_clips(
        llm,
        candidates,
        video_title=meta["title"] or "",
        num_clips=settings.num_clips,
        batch_size=settings.max_candidates_per_call,
        min_gap=settings.min_gap_seconds,
    )
    (run_dir / "clips.json").write_text(json.dumps([asdict(c) for c in clips], indent=2))

    outputs = []
    for clip in clips:
        outputs.append(render_clip(video, clip, transcript.words, run_dir, settings, captions))
    return outputs


def render_clip(video: Path, clip: Clip, words, run_dir: Path, s: Settings, captions: bool) -> Path:
    track = track_faces(video, clip.start, clip.end, s.face_sample_fps, s.crop_smoothing)
    vf = crop_filter(track, s.out_width, s.out_height)
    ass = None
    if captions:
        ass = run_dir / f"{clip.rank:02d}.ass"
        ass.write_text(
            build_ass(
                words, clip.start, clip.end, w=s.out_width, h=s.out_height,
                font=s.caption_font, size=s.caption_font_size, per_line=s.caption_words_per_line,
            )
        )  # fmt: skip
    out = run_dir / f"{clip.rank:02d}-{slug(clip.title)}.mp4"
    run(ffmpeg_cmd(video, out, clip.start, clip.end, vf, ass, crf=s.crf, preset=s.preset))
    log.info("rendered #%d %s (%.0fs, score %.0f)", clip.rank, out.name, clip.duration, clip.score)
    return out
