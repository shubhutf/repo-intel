import numpy as np

from repo_intel.chunker import Chunk
from repo_intel.rerank import Reranker, rerank
from repo_intel.search import ranks


class FakeCrossEncoder:
    """Scores a pair by whether the chunk's code contains the word 'fix'."""

    def predict(self, pairs, batch_size=16):
        return [1.0 if "fix" in text else 0.0 for _, text in pairs]


def chunk(name, code):
    return Chunk("app.py", name, "function", 1, 2, code)


CHUNKS = [chunk("a", "def a(): pass"), chunk("b", "def b(): fix()"), chunk("c", "def c(): pass"), chunk("d", "def d(): fix()")]


def test_reranker_reorders_the_shortlist():
    first_stage = np.array([0.9, 0.8, 0.7, 0.1])  # d is last, outside a shortlist of 3
    final = rerank(first_stage, CHUNKS, "issue", Reranker("fake", model=FakeCrossEncoder()), top_n=3)
    order = [CHUNKS[i].name for i in np.argsort(-final)]
    # b (the only shortlisted 'fix') jumps to the top; a and c follow; d stays below the shortlist
    assert order == ["b", "a", "c", "d"] or order == ["b", "c", "a", "d"]
    assert ranks(final)[3] == 4


def test_chunks_outside_the_shortlist_keep_their_first_stage_order():
    first_stage = np.array([0.9, 0.1, 0.5, 0.3])
    final = rerank(first_stage, CHUNKS, "issue", Reranker("fake", model=FakeCrossEncoder()), top_n=1)
    assert [CHUNKS[i].name for i in np.argsort(-final)] == ["a", "c", "d", "b"]
