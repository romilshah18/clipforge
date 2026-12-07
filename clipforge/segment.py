"""Turn a word stream into sentences, then into clip-sized candidate windows.

The LLM never invents timestamps. It picks from candidates whose boundaries already sit on
sentence edges, so every clip starts and ends cleanly.
"""

from __future__ import annotations

from .models import Candidate, Sentence, Word

TERMINAL = (".", "?", "!")


def split_sentences(words: list[Word], pause_split: float = 0.8) -> list[Sentence]:
    sentences: list[Sentence] = []
    current: list[Word] = []
    for i, w in enumerate(words):
        current.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        long_pause = nxt is not None and (nxt.start - w.end) >= pause_split
        if w.text.endswith(TERMINAL) or long_pause or nxt is None:
            sentences.append(Sentence(len(sentences), current))
            current = []
    return sentences


def build_candidates(
    sentences: list[Sentence], min_seconds: float, max_seconds: float, stride: int = 1
) -> list[Candidate]:
    """Every sentence-aligned window whose duration falls in [min, max].

    For each start sentence we take the shortest window that clears min_seconds and then a
    longer one near the max, which keeps the candidate list small without losing range.
    """
    out: list[Candidate] = []
    n = len(sentences)
    for i in range(0, n, stride):
        start = sentences[i].start
        picked: list[int] = []
        for j in range(i, n):
            dur = sentences[j].end - start
            if dur > max_seconds:
                break
            if dur >= min_seconds:
                picked.append(j)
        if not picked:
            continue
        for j in sorted({picked[0], picked[-1]}):
            text = " ".join(s.text for s in sentences[i : j + 1])
            out.append(Candidate(len(out), i, j, start, sentences[j].end, text))
    return out


def overlaps(a: tuple[float, float], b: tuple[float, float], gap: float = 0.0) -> bool:
    return a[0] < b[1] + gap and b[0] < a[1] + gap
