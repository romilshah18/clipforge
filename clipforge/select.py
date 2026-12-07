"""Highlight selection: the LLM ranks sentence-aligned candidates, code enforces the rules."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from .llm import StructuredLLM
from .models import Candidate, Clip
from .segment import overlaps

log = logging.getLogger(__name__)

SYSTEM = """You are a short-form video editor. You pick moments from long videos that will hold a
viewer on a vertical feed with the sound on.

A good clip:
- opens with a hook in the first 3 seconds (a claim, a question, a surprising number, conflict)
- is self-contained: no "as I said earlier", no dangling references
- has a payoff before it ends (an answer, a punchline, a takeaway)

Score each pick 0-100 for how likely a cold viewer watches to the end. Only use candidate ids
from the list. Never invent text or timestamps."""


class Pick(BaseModel):
    candidate_id: int
    score: float = Field(ge=0, le=100)
    title: str = Field(description="On-screen title, max 8 words")
    hook: str = Field(description="The opening line that earns the next 3 seconds")
    reason: str = Field(description="One sentence: why this works as a standalone clip")


class Picks(BaseModel):
    picks: list[Pick]


def _prompt(candidates: list[Candidate], video_title: str, want: int) -> str:
    lines = [
        f"Video: {video_title}",
        f"Return up to {want * 2} picks, best first.",
        "",
        "Candidates:",
    ]
    for c in candidates:
        lines.append(f"[{c.id}] ({c.duration:.0f}s) {c.text}")
    return "\n".join(lines)


def select_clips(
    llm: StructuredLLM,
    candidates: list[Candidate],
    *,
    video_title: str,
    num_clips: int,
    batch_size: int = 120,
    min_gap: float = 5.0,
) -> list[Clip]:
    by_id = {c.id: c for c in candidates}
    scored: list[tuple[Pick, Candidate]] = []

    # Map: score each batch independently so long videos fit any context budget.
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        result = llm.generate(
            system=SYSTEM, prompt=_prompt(batch, video_title, num_clips), schema=Picks
        )
        valid_ids = {c.id for c in batch}
        for p in result.picks:
            if p.candidate_id in valid_ids:
                scored.append((p, by_id[p.candidate_id]))
            else:
                log.warning("dropping hallucinated candidate id %s", p.candidate_id)

    # Reduce: greedy non-overlapping selection by score.
    scored.sort(key=lambda pc: pc[0].score, reverse=True)
    chosen: list[tuple[Pick, Candidate]] = []
    for pick, cand in scored:
        if any(overlaps((cand.start, cand.end), (c.start, c.end), min_gap) for _, c in chosen):
            continue
        chosen.append((pick, cand))
        if len(chosen) == num_clips:
            break

    return [
        Clip(rank, c.start, c.end, p.title, p.hook, p.reason, p.score)
        for rank, (p, c) in enumerate(chosen, start=1)
    ]
