import numpy as np
import pytest

from repo_intel import engine
from repo_intel.chunker import Chunk, chunk_repo
from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher, index_repo, update_index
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
    assert {c.file_path for c in index_repo(tmp_path, index_dir=tmp_path / "index")} == {"pkg/core.py"}


def make_repo(root, files):
    for rel_path, code in files.items():
        (root / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (root / rel_path).write_text(code)


def names(chunks):
    return sorted(f"{c.file_path}::{c.name}" for c in chunks)


def test_second_run_reuses_everything_and_gives_the_same_chunks(tmp_path):
    repo, index = tmp_path / "repo", tmp_path / "index"
    make_repo(repo, {"a.py": "def f():\n    pass\n", "pkg/b.py": "def g():\n    pass\n"})
    first, stats1 = update_index(repo, index)
    second, stats2 = update_index(repo, index)
    assert (stats1.chunked, stats1.reused) == (2, 0)
    assert (stats2.chunked, stats2.reused) == (0, 2)
    assert second == first == chunk_repo(repo)  # identical to chunking from scratch


def test_edited_new_and_deleted_files(tmp_path):
    repo, index = tmp_path / "repo", tmp_path / "index"
    make_repo(repo, {"a.py": "def old():\n    pass\n", "b.py": "def keep():\n    pass\n", "c.py": "def gone():\n    pass\n"})
    update_index(repo, index)

    make_repo(repo, {"a.py": "def new():\n    pass\n", "d.py": "def added():\n    pass\n"})  # edit a, add d
    (repo / "c.py").unlink()  # delete c
    chunks, stats = update_index(repo, index)

    assert names(chunks) == ["a.py::new", "b.py::keep", "d.py::added"]
    assert (stats.files, stats.reused, stats.chunked, stats.removed) == (3, 1, 2, 1)
    assert sorted(chunks, key=lambda c: c.file_path) == sorted(chunk_repo(repo), key=lambda c: c.file_path)


def test_index_from_older_code_is_ignored(tmp_path, monkeypatch):
    repo, index = tmp_path / "repo", tmp_path / "index"
    make_repo(repo, {"a.py": "def f():\n    pass\n"})
    update_index(repo, index)
    monkeypatch.setattr(engine, "INDEX_VERSION", engine.INDEX_VERSION + 1)  # e.g. the chunker changed
    _, stats = update_index(repo, index)
    assert (stats.chunked, stats.reused) == (1, 0)


def test_examples_are_skipped_unless_the_query_names_them(tmp_path):
    s = Searcher(Embedder(cache_dir=tmp_path, model=FakeModel()))
    searched, _ = s.search(CHUNKS, "saving a file crashes")
    assert [c.name for c in searched] == ["save_file", "load_file"]

    searched, _ = s.search(CHUNKS, "examples/demo.py crashes when saving")
    assert [c.name for c in searched] == ["save_file", "load_file", "main"]


def test_code_and_docs_are_ranked_apart(tmp_path):
    docs = Chunk("doc/user-guide/io.md", "doc/user-guide/io.md", "text", 1, 2, "Saving files\nUse save save save")
    s = Searcher(Embedder(cache_dir=tmp_path, model=FakeModel()))
    searched, scores = s.search([*CHUNKS, docs], "saving a file crashes")
    assert [c.name for c in searched] == ["save_file", "load_file"]  # docs never push code down
    assert len(scores) == 2
    # The docs list: doc/ is not skipped here (docs there are real answers), and no code comes in.
    searched, scores = s.search_docs([*CHUNKS, docs], "saving a file crashes")
    assert [c.name for c in searched] == ["doc/user-guide/io.md"] and len(scores) == 1
    assert len(s.search_docs(CHUNKS, "saving")[0]) == 0  # a repo without docs: an empty list


def test_index_repo_includes_docs_and_configs(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo, {"pkg/core.py": "def run():\n    pass\n", "docs/guide.md": "# Guide\n", "pyproject.toml": "[x]\n",
                     "doc/whats-new.rst": "v1\n", "tests/data.txt": "x\n"})
    chunks = index_repo(repo, index_dir=tmp_path / "index")
    assert {(c.file_path, c.kind) for c in chunks} == {
        ("pkg/core.py", "function"), ("docs/guide.md", "text"), ("pyproject.toml", "text")
    }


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
