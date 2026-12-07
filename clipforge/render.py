from __future__ import annotations

import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def ffmpeg_cmd(
    src: Path,
    out: Path,
    start: float,
    end: float,
    vf_crop: str,
    ass: Path | None,
    *,
    crf: int,
    preset: str,
) -> list[str]:
    vf = vf_crop
    if ass is not None:
        # ffmpeg filter args need ':' and '\' escaped in paths
        esc = str(ass).replace("\\", "/").replace(":", r"\:")
        vf += f",subtitles='{esc}'"
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(src),
        "-vf", vf,
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
        "-movflags", "+faststart",
        str(out),
    ]  # fmt: skip


def run(cmd: list[str]) -> None:
    log.debug("%s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-800:]}")
