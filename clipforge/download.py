from __future__ import annotations

import logging
from pathlib import Path

from yt_dlp import YoutubeDL

log = logging.getLogger(__name__)


def download(url: str, dest: Path) -> tuple[Path, dict]:
    """Download best <=1080p mp4 plus metadata. Returns (video_path, info)."""
    dest.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(dest / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    log.info("downloaded %s (%ss) -> %s", info.get("title"), info.get("duration"), path)
    return path, {
        "id": info.get("id"),
        "title": info.get("title"),
        "channel": info.get("channel"),
        "duration": info.get("duration"),
        "chapters": info.get("chapters") or [],
    }
