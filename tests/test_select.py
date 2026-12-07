from clipforge.models import Candidate
from clipforge.select import Pick, Picks, select_clips


class FakeLLM:
    def __init__(self, picks):
        self.picks = picks
        self.calls = 0

    def generate(self, *, system, prompt, schema):
        self.calls += 1
        return Picks(picks=self.picks)


def cands():
    return [
        Candidate(0, 0, 3, 0, 30, "a"),
        Candidate(1, 2, 5, 20, 50, "b"),  # overlaps 0
        Candidate(2, 8, 10, 100, 130, "c"),
    ]


def test_drops_hallucinated_ids_and_overlaps():
    llm = FakeLLM(
        [
            Pick(candidate_id=1, score=90, title="t", hook="h", reason="r"),
            Pick(candidate_id=0, score=80, title="t", hook="h", reason="r"),
            Pick(candidate_id=99, score=99, title="t", hook="h", reason="r"),
            Pick(candidate_id=2, score=70, title="t", hook="h", reason="r"),
        ]
    )
    clips = select_clips(llm, cands(), video_title="v", num_clips=5)
    assert [(c.start, c.end) for c in clips] == [(20, 50), (100, 130)]
    assert [c.rank for c in clips] == [1, 2]


def test_batches_long_candidate_lists():
    llm = FakeLLM([])
    select_clips(llm, cands() * 50, video_title="v", num_clips=3, batch_size=40)
    assert llm.calls == 4
