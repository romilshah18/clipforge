from clipforge.captions import build_ass, chunk, ts
from clipforge.models import Word


def test_ts_format():
    assert ts(0) == "0:00:00.00"
    assert ts(3725.5) == "1:02:05.50"


def test_chunk_breaks_on_punctuation():
    ws = [Word("one", 0, 1), Word("two,", 1, 2), Word("three", 2, 3), Word("four", 3, 4)]
    assert [len(c) for c in chunk(ws, 3)] == [2, 2]


def test_ass_is_relative_to_clip_start():
    ws = [Word("hi", 10.0, 10.5), Word("there.", 10.5, 11.0)]
    ass = build_ass(ws, 10.0, 20.0, w=1080, h=1920, font="Inter", size=70, per_line=3)
    assert "Dialogue: 0,0:00:00.00,0:00:00.50" in ass
    assert ass.count("Dialogue:") == 2
