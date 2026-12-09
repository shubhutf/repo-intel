from pathlib import Path

import numpy as np

from repo_intel.chunker import Chunk
from repo_intel.embedder import Embedder, cache_root


class FakeModel:
    """Stands in for SentenceTransformer: deterministic vectors, and records what it was asked to embed."""

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = np.array([[len(t), t.count("a"), 1.0] for t in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def make_chunk(name, code):
    return Chunk("pkg/mod.py", name, "function", 1, 2, code)


def test_embeds_one_unit_vector_per_chunk(tmp_path):
    embedder = Embedder(cache_dir=tmp_path, model=FakeModel())
    vectors = embedder.embed_chunks([make_chunk("a", "def a(): pass"), make_chunk("b", "def b(): return 1")])
    assert vectors.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_unchanged_chunks_are_not_embedded_again(tmp_path):
    model = FakeModel()
    embedder = Embedder(cache_dir=tmp_path, model=model)
    first = embedder.embed_chunks([make_chunk("a", "def a(): pass")])

    # Second run: one old chunk and one new one. Only the new one should reach the model.
    second = embedder.embed_chunks([make_chunk("a", "def a(): pass"), make_chunk("b", "def b(): pass")])

    assert len(model.calls) == 2
    assert len(model.calls[1]) == 1 and "def b()" in model.calls[1][0]
    assert np.array_equal(first[0], second[0])


def test_cache_survives_a_restart(tmp_path):
    chunks = [make_chunk("a", "def a(): pass")]
    Embedder(cache_dir=tmp_path, model=FakeModel()).embed_chunks(chunks)

    model = FakeModel()
    Embedder(cache_dir=tmp_path, model=model).embed_chunks(chunks)  # fresh object, same cache dir
    assert model.calls == []


def test_changing_model_or_max_tokens_does_not_reuse_vectors(tmp_path):
    chunks = [make_chunk("a", "def a(): pass")]
    Embedder("model-x", cache_dir=tmp_path, model=FakeModel()).embed_chunks(chunks)

    other_model = FakeModel()
    Embedder("model-y", cache_dir=tmp_path, model=other_model).embed_chunks(chunks)
    shorter = FakeModel()
    Embedder("model-x", max_tokens=128, cache_dir=tmp_path, model=shorter).embed_chunks(chunks)

    assert len(other_model.calls) == 1
    assert len(shorter.calls) == 1


def test_duplicate_chunks_are_embedded_once(tmp_path):
    model = FakeModel()
    embedder = Embedder(cache_dir=tmp_path, model=model)
    vectors = embedder.embed_chunks([make_chunk("a", "def a(): pass"), make_chunk("a", "def a(): pass")])
    assert len(model.calls[0]) == 1
    assert vectors.shape[0] == 2


def test_cache_root_env_then_checkout_then_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REPO_INTEL_CACHE", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert cache_root() == tmp_path / "home" / ".cache" / "repo-intel"  # pip install: no folders in the cwd
    (tmp_path / "data" / "cache").mkdir(parents=True)
    assert cache_root() == Path("data/cache")  # a checkout keeps its existing caches
    monkeypatch.setenv("REPO_INTEL_CACHE", str(tmp_path / "mine"))
    assert cache_root() == tmp_path / "mine"  # the user's choice wins
