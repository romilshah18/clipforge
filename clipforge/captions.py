"""Word-synced captions as ASS subtitles: short lines, active word highlighted."""

from __future__ import annotations

from .models import Word

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},&H00FFFFFF,&H0000E5FF,&H00101010,&H80000000,1,0,0,0,100,100,0,0,1,6,2,2,80,80,{margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ts(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def chunk(words: list[Word], per_line: int) -> list[list[Word]]:
    lines, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) == per_line or w.text.endswith((".", "?", "!", ",")):
            lines.append(cur)
            cur = []
    if cur:
        lines.append(cur)
    return lines


def build_ass(
    words: list[Word],
    clip_start: float,
    clip_end: float,
    *,
    w: int,
    h: int,
    font: str,
    size: int,
    per_line: int,
) -> str:
    inside = [x for x in words if x.start >= clip_start and x.end <= clip_end]
    out = [HEADER.format(w=w, h=h, font=font, size=size, margin=int(h * 0.28))]
    for line in chunk(inside, per_line):
        for k, active in enumerate(line):
            start = active.start - clip_start
            end = (line[k + 1].start if k + 1 < len(line) else active.end) - clip_start
            parts = [
                r"{\c&H0000E5FF&\fscx108\fscy108}" + x.text.upper() + r"{\r}"
                if x is active
                else x.text.upper()
                for x in line
            ]
            out.append(f"Dialogue: 0,{ts(start)},{ts(end)},Cap,,0,0,0,,{' '.join(parts)}")
    return "\n".join(out) + "\n"
