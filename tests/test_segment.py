from clipforge.models import Word
from clipforge.segment import build_candidates, overlaps, split_sentences


def words_from(spec):
    """spec: list of (text, start, end)"""
    return [Word(t, s, e) for t, s, e in spec]


def test_split_on_punctuation_and_pause():
    ws = words_from(
        [("Hello", 0, 0.4), ("world.", 0.5, 0.9), ("Next", 1.0, 1.3), ("bit", 3.0, 3.3)]
    )
    sents = split_sentences(ws, pause_split=0.8)
    assert [s.text for s in sents] == ["Hello world.", "Next", "bit"]


def test_candidates_respect_bounds_and_align_to_sentences():
    ws = []
    t = 0.0
    for i in range(30):
        ws.append(Word(f"s{i}.", t, t + 4.0))
        t += 5.0
    sents = split_sentences(ws)
    cands = build_candidates(sents, min_seconds=20, max_seconds=40)
    assert cands
    for c in cands:
        assert 20 <= c.duration <= 40
        assert c.start == sents[c.first_sentence].start
        assert c.end == sents[c.last_sentence].end


def test_overlaps_with_gap():
    assert overlaps((0, 10), (12, 20), gap=5)
    assert not overlaps((0, 10), (16, 20), gap=5)
