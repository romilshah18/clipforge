from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from .models import Transcript, Word
from .segment import split_sentences

log = logging.getLogger(__name__)


def transcribe(
    media: Path,
    cache: Path,
    *,
    model_size: str,
    device: str = "auto",
    compute_type: str = "auto",
    pause_split: float = 0.8,
) -> Transcript:
    """Word-level transcript via faster-whisper, cached as JSON next to the media."""
    if cache.exists():
        raw = json.loads(cache.read_text())
        words = [Word(**w) for w in raw["words"]]
        return Transcript(
            language=raw["language"],
            duration=raw["duration"],
            words=words,
            sentences=split_sentences(words, pause_split),
        )

    from faster_whisper import WhisperModel  # heavy import, keep lazy

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
        str(media),
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        beam_size=5,
    )
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            if w.word.strip():
                words.append(
                    Word(w.word.strip(), float(w.start), float(w.end), float(w.probability))
                )

    log.info("transcribed %d words, language=%s", len(words), info.language)
    cache.write_text(
        json.dumps(
            {
                "language": info.language,
                "duration": info.duration,
                "words": [asdict(w) for w in words],
            }
        )
    )
    return Transcript(info.language, info.duration, words, split_sentences(words, pause_split))
