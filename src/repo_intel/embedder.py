"""Turn chunks into embedding vectors, with a cache so unchanged code is never embedded twice.

The cache key is a hash of (model name, max token length, chunk text). If any of these
change, the vector would change too, so a new key forces re-embedding. Keying on the
text alone would silently mix vectors from different models after a model switch.
"""

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from repo_intel.chunker import Chunk

# bge-small: 33M params, 384 dims, reads up to 512 tokens, ~65 ms/chunk on a laptop CPU.
# gte-modernbert-base (8192-token context, trained with code) is the candidate to compare
# against on the eval set; see EXPERIMENTS.md.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MAX_TOKENS = 512
SAVE_EVERY = 2048  # new vectors between cache saves (~2 min of embedding on a laptop CPU)

logger = logging.getLogger(__name__)


def cache_root() -> Path:
    """Where embeddings and indexes are saved, decided when they are first needed:
    1. $REPO_INTEL_CACHE, if set;
    2. data/cache in the current folder, if it exists (a checkout of this repo: the eval's caches);
    3. otherwise ~/.cache/repo-intel, so a pip-installed tool doesn't create folders wherever it runs.
    """
    if os.environ.get("REPO_INTEL_CACHE"):
        return Path(os.environ["REPO_INTEL_CACHE"]).expanduser()
    if Path("data/cache").is_dir():
        return Path("data/cache")
    return Path.home() / ".cache" / "repo-intel"


def chunk_text(chunk: Chunk) -> str:
    """The text we embed for a chunk: path and name carry meaning too (e.g. "skipping.py")."""
    return f"{chunk.file_path}\n{chunk.name}\n{chunk.code}"


class EmbeddingCache:
    """A dict of hash -> vector, stored on disk as one .npz file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.vectors: dict[str, np.ndarray] = {}
        if self.path.exists():
            data = np.load(self.path)
            self.vectors = dict(zip(data["keys"].tolist(), data["vectors"]))

    def save(self):
        if not self.vectors:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self.vectors)
        # Write to a temp file, then rename: a crash mid-write can't corrupt the existing cache.
        temp_path = self.path.with_suffix(".tmp")
        with open(temp_path, "wb") as file:
            np.savez(file, keys=np.array(keys), vectors=np.stack([self.vectors[k] for k in keys]))
        os.replace(temp_path, self.path)


class Embedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        cache_dir: Path | None = None,  # None: cache_root() (see below)
        model=None,  # tests pass a fake model here, so they don't download anything
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self._model = model
        cache_file = model_name.replace("/", "__") + f"__{max_tokens}.npz"
        self.cache = EmbeddingCache(Path(cache_dir or cache_root()) / cache_file)

    @property
    def model(self):
        """Load the model only when something actually needs embedding (loading takes seconds)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import, so do it lazily
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()  # "Loading weights" bar: noise when loading from disk takes <1 s
            try:  # the downloaded copy first: no Hugging Face Hub check (~2 s and warnings) on every run
                self._model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
            except OSError:  # first run on this machine: download it
                self._model = SentenceTransformer(self.model_name, device="cpu")
            self._model.max_seq_length = self.max_tokens
        return self._model

    def embed_chunks(self, chunks: list[Chunk], save: bool = True) -> np.ndarray:
        """Return one row per chunk (unit-length vectors), embedding only chunks not in the cache.
        save=False leaves writing the cache file to the caller (the MCP server embeds a big repo
        in small slices and saves every few slices, not after each one)."""
        texts = [chunk_text(chunk) for chunk in chunks]
        keys = [self._key(text) for text in texts]

        # A dict keyed by hash: identical chunks (same text) are embedded only once.
        missing = list({key: text for key, text in zip(keys, texts) if key not in self.cache.vectors}.items())
        # Embed and save in slices: if a long run crashes or is stopped, at most one slice is lost.
        for start in range(0, len(missing), SAVE_EVERY):
            part = missing[start : start + SAVE_EVERY]
            vectors = self.model.encode([text for _, text in part], batch_size=16, normalize_embeddings=True)
            for (key, _), vector in zip(part, vectors):
                self.cache.vectors[key] = vector.astype(np.float32)
            if save:
                self.cache.save()
            logger.info("embedded %d/%d new chunks", start + len(part), len(missing))

        if not keys:
            return np.empty((0, 0), dtype=np.float32)
        return np.stack([self.cache.vectors[key] for key in keys])

    def count_cached(self, chunks: list[Chunk]) -> int:
        """How many of these chunks already have a vector in the cache."""
        return sum(self._key(chunk_text(chunk)) in self.cache.vectors for chunk in chunks)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query (e.g. an issue's text). Not cached: queries are one-off."""
        return self.model.encode([query], normalize_embeddings=True)[0].astype(np.float32)

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\n{self.max_tokens}\n{text}".encode()).hexdigest()
