from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(slots=True)
class Sentence:
    """A run of words that ends on terminal punctuation or a long pause."""

    index: int
    words: list[Word]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        return " ".join(w.text.strip() for w in self.words).strip()


@dataclass(slots=True)
class Transcript:
    language: str
    duration: float
    words: list[Word]
    sentences: list[Sentence] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A contiguous span of sentences the LLM can choose from."""

    id: int
    first_sentence: int
    last_sentence: int
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class Clip:
    rank: int
    start: float
    end: float
    title: str
    hook: str
    reason: str
    score: float

    @property
    def duration(self) -> float:
        return self.end - self.start
