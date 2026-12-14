import numpy as np

from repo_intel.chunker import Chunk
from repo_intel.search import (
    format_results,
    format_triage,
    ranks,
    reciprocal_rank_fusion,
    search_chunks,
    search_files,
    top_k_indices,
)


def unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def chunk(file_path, name):
    return Chunk(file_path, name, "function", 1, 2, f"def {name}(): pass")


# Three files; vectors point in different directions in 3D.
CHUNKS = [
    chunk("auth.py", "login"),
    chunk("auth.py", "logout"),
    chunk("db.py", "connect"),
    chunk("ui.py", "render"),
]
VECTORS = np.stack([unit(1, 0, 0), unit(0.8, 0.6, 0), unit(0, 1, 0), unit(0, 0, 1)])


def test_top_k_returns_best_first():
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    assert top_k_indices(scores, 3).tolist() == [1, 3, 2]


def test_top_k_matches_a_full_sort():
    scores = np.random.default_rng(0).random(1000)
    assert top_k_indices(scores, 10).tolist() == np.argsort(-scores)[:10].tolist()


def test_top_k_handles_k_larger_than_n_and_zero():
    scores = np.array([0.2, 0.8])
    assert top_k_indices(scores, 5).tolist() == [1, 0]
    assert top_k_indices(scores, 0).tolist() == []


def test_search_chunks_ranks_by_cosine_similarity():
    hits = search_chunks(unit(1, 0.1, 0), CHUNKS, VECTORS, k=2)
    assert [h.chunk.name for h in hits] == ["login", "logout"]
    assert hits[0].score > hits[1].score


def test_scores_are_cosine_similarities():
    hits = search_chunks(unit(1, 0, 0), CHUNKS, VECTORS, k=4)
    scores = {h.chunk.name: round(h.score, 3) for h in hits}
    assert scores == {"login": 1.0, "logout": 0.8, "connect": 0.0, "render": 0.0}


def test_search_files_scores_a_file_by_its_best_chunk():
    hits = search_files(unit(0, 1, 0), CHUNKS, VECTORS, k=3)
    assert [h.file_path for h in hits] == ["db.py", "auth.py", "ui.py"]
    auth = hits[1]
    assert auth.best_chunk.name == "logout"  # logout (0.6) beats login (0.0)
    assert round(auth.score, 3) == 0.6


def test_search_files_lists_each_file_once():
    hits = search_files(unit(1, 0, 0), CHUNKS, VECTORS, k=10)
    paths = [h.file_path for h in hits]
    assert len(paths) == len(set(paths)) == 3


def test_ranks_ties_share_the_best_rank():
    assert ranks(np.array([0.5, 0.0, 0.9, 0.0])).tolist() == [2, 3, 1, 3]


def test_rrf_rewards_being_high_in_either_list():
    dense = np.array([0.9, 0.8, 0.1])  # ranks 1, 2, 3
    bm25 = np.array([0.0, 5.0, 9.0])  # ranks 3, 2, 1
    fused = reciprocal_rank_fusion(dense, bm25, k=60)
    # chunk 1 is 2nd in both lists; chunks 0 and 2 are 1st in one and 3rd in the other
    assert fused[0] == fused[2] == 1 / 61 + 1 / 63
    assert fused[1] == 2 / 62


def test_format_triage_lists_files_with_links_to_the_best_lines():
    chunks = [
        Chunk("pkg/save.py", "save_file", "function", 3, 9, "def save_file(): ..."),
        Chunk("pkg/save.py", "helper", "function", 12, 14, "def helper(): ..."),
        Chunk("pkg/view.py", "index", "function", 1, 2, "def index(): ..."),
    ]
    scores = np.array([0.9, 0.2, 0.5])
    comment = format_triage(chunks, scores, k=2, link="https://github.com/o/r/blob/abc123")
    assert "1. [`pkg/save.py`](https://github.com/o/r/blob/abc123/pkg/save.py#L3-L9): best match `save_file`" in comment
    assert "2. [`pkg/view.py`]" in comment
    assert "3." not in comment  # k files only
    assert "`pkg/save.py`: best match" in format_triage(chunks, scores, k=1)  # no link: plain path


def test_docs_list_is_added_after_the_code_results():
    code = [Chunk("pkg/io.py", "save", "function", 3, 9, "def save(): ...")]
    docs = [Chunk("doc/io.md", "doc/io.md", "text", 1, 40, "Saving"), Chunk("pyproject.toml", "pyproject.toml", "text", 1, 5, "[x]")]
    out = format_results(code, np.array([1.0]), 10, docs=(docs, np.array([0.2, 0.9])))
    assert out.endswith("Docs and config files that may need a change too:\n"
                        " 1. pyproject.toml  (best match: lines 1-5)\n 2. doc/io.md  (best match: lines 1-40)")
    assert "Docs and config" not in format_results(code, np.array([1.0]), 10, docs=([], np.array([])))
    comment = format_triage(code, np.array([1.0]), docs=(docs, np.array([0.2, 0.9])), link="https://x/blob/abc")
    assert "- [`pyproject.toml`](https://x/blob/abc/pyproject.toml#L1-L5) (lines 1-5)" in comment
