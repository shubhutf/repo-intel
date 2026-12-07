import numpy as np
import pytest

from repo_intel.chunker import Chunk
from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher, index_repo
from repo_intel.search import reciprocal_rank_fusion


class FakeModel:
    """Deterministic vectors: how often a text mentions 'save', 'load' and anything else."""

    def encode(self, texts, **kwargs):
        vectors = np.array([[t.count("save"), t.count("load"), 1.0] for t in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def chunk(file_path, name, code):
    return Chunk(file_path, name, "function", 1, len(code.splitlines()), code)


CHUNKS = [
    chunk("pkg/storage.py", "save_file", "def save_file(path):\n    write(path)"),
    chunk("pkg/storage.py", "load_file", "def load_file(path):\n    read(path)"),
    chunk("examples/demo.py", "main", "def main():\n    save_file('x')  # save save save"),
]


def test_index_repo_skips_test_files(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pkg" / "core.py").write_text("def run():\n    pass\n")
    (tmp_path / "pkg" / "test_core.py").write_text("def test_run():\n    pass\n")
    (tmp_path / "tests" / "helpers.py").write_text("def helper():\n    pass\n")
    assert {c.file_path for c in index_repo(tmp_path)} == {"pkg/core.py"}


def test_examples_are_skipped_unless_the_query_names_them(tmp_path):
    s = Searcher(Embedder(cache_dir=tmp_path, model=FakeModel()))
    searched, _ = s.search(CHUNKS, "saving a file crashes")
    assert [c.name for c in searched] == ["save_file", "load_file"]

    searched, _ = s.search(CHUNKS, "examples/demo.py crashes when saving")
    assert [c.name for c in searched] == ["save_file", "load_file", "main"]


def test_hybrid_is_the_fusion_of_dense_and_bm25(tmp_path):
    s = Searcher(Embedder(cache_dir=tmp_path, model=FakeModel()))
    searched, scores = s.search(CHUNKS, "save_file breaks")
    expected = reciprocal_rank_fusion(s.dense_scores(searched, "save_file breaks"),
                                      s.bm25_scores(searched, "save_file breaks"))
    assert np.allclose(scores, expected)
    assert searched[int(np.argmax(scores))].name == "save_file"


def test_long_chunk_scores_by_its_best_window(tmp_path):
    filler = "\n".join(f"    x{i} = compute({i})" for i in range(200))  # far past one window
    long_chunk = chunk("pkg/big.py", "big", f"def big():\n{filler}\n    special_token()")
    other = chunk("pkg/small.py", "small", "def small():\n    special_token()\n" + "    pass\n" * 3)
    query = "special_token"
    windowed = Searcher(Embedder(cache_dir=tmp_path, model=FakeModel()), method="bm25")
    whole = Searcher(Embedder(cache_dir=tmp_path, model=FakeModel()), method="bm25", bm25_windows=False)
    _, with_windows = windowed.search([long_chunk, other], query)
    _, without = whole.search([long_chunk, other], query)
    # Read whole, the match is drowned out by 200 lines of other words; its own window keeps it strong.
    assert with_windows[0] > without[0]


def test_unknown_method_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        Searcher(Embedder(cache_dir=tmp_path, model=FakeModel()), method="magic")
