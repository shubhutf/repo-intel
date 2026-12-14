"""The one search pipeline. The CLI, the MCP server (later) and the eval all call this,
so the number we measure is the number users get.

  index_repo(root)                -> every chunk of a repo: Python by its grammar, docs and configs
                                     as text windows (test files skipped; only files changed
                                     since the last run are parsed again)
  Searcher(embedder).search(...)  -> the code chunks that were searched + one score per chunk
  Searcher(embedder).search_docs(...) -> the same for docs and config files, ranked on their own

Why two lists: ranked together with code, docs pushed code down (SWE-bench dev R@3 83% -> 63%:
django's docs explain every feature in plain English, like a bug report does). Ranked apart,
the code ranking is exactly what it was, and the docs list finds docs-only fixes too.

What happens for one query (each step was measured on the dev split, see EXPERIMENTS.md):
  1. Drop example/tutorial/doc .py scripts, unless the query names the file. (Day 9)
  2. Dense score: cosine similarity of chunk and query embeddings.          (Day 6)
  3. BM25 score: keyword match; a long chunk scores as its best window.     (Days 7, 9)
  4. Fuse the two rankings with Reciprocal Rank Fusion.                     (Day 7)
The flags exist only so the eval can switch a step off and measure what it was worth;
the defaults are the production pipeline.
"""

import gzip
import hashlib
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from repo_intel.bm25 import BM25, tokenize
from repo_intel.chunker import (
    Chunk,
    chunk_file,
    is_example_file,
    is_test_file,
    named_in,
    source_files,
    split_into_windows,
)
from repo_intel.embedder import Embedder, cache_root, chunk_text
from repo_intel.search import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

METHODS = ("dense", "bm25", "hybrid")


# Bump whenever chunking or the test-file rule changes: indexes saved by older code are then ignored.
INDEX_VERSION = 3  # 2: @overload stubs skipped (Day 15). 3: docs and config files indexed as text


@dataclass
class IndexStats:
    files: int = 0  # source files in the repo now
    reused: int = 0  # unchanged since the last run: chunks loaded from the saved index
    chunked: int = 0  # new or edited: parsed again
    removed: int = 0  # in the saved index but gone from the repo


def index_repo(root: str | Path, index_dir: Path | None = None) -> list[Chunk]:
    """Every chunk under `root` (code, docs, configs), without test files (they are decoys for "where is the fix").
    Only files that changed since the last run are parsed again (see update_index)."""
    chunks, stats = update_index(root, index_dir)
    logger.info("indexed %d files: %d unchanged, %d (re)chunked, %d removed",
                stats.files, stats.reused, stats.chunked, stats.removed)
    return chunks


def update_index(root: str | Path, index_dir: Path | None = None) -> tuple[list[Chunk], IndexStats]:
    """Incremental indexing. The saved index maps each file to (fingerprint of its bytes, its chunks).
    A file whose fingerprint matches is reused as is; new or edited files are parsed again; files
    no longer in the repo simply aren't carried over. Reading and hashing every file is fast
    (~1 s for django); parsing is the slow part, and only changed files pay for it.

    Content fingerprints, not git or timestamps: they also see uncommitted edits (you search while
    you code), and switching branches back and forth reuses everything that ends up identical."""
    root = Path(root)
    index_file = Path(index_dir or cache_root() / "index") / _index_name(root)
    saved = _load_index(index_file)

    files: dict[str, tuple[str, list[Chunk]]] = {}
    stats = IndexStats()
    for path in source_files(root):
        rel_path = path.relative_to(root).as_posix()
        if is_test_file(rel_path):  # skip before parsing: django has ~2,000 test files
            continue
        data = path.read_bytes()
        fingerprint = hashlib.sha256(data).hexdigest()
        if rel_path in saved and saved[rel_path][0] == fingerprint:
            files[rel_path] = saved[rel_path]
            stats.reused += 1
        else:
            files[rel_path] = (fingerprint, chunk_file(data, rel_path))
            stats.chunked += 1
    stats.files = len(files)
    stats.removed = len(saved.keys() - files.keys())

    if stats.chunked or stats.removed or not index_file.exists():
        _save_index(index_file, files)
    return [chunk for _, file_chunks in files.values() for chunk in file_chunks], stats


def _index_name(root: Path) -> str:
    """One index per repo folder: its name plus a short hash of its full path (two clones can share a name)."""
    full_path = str(root.resolve())
    return f"{root.resolve().name}__{hashlib.sha256(full_path.encode()).hexdigest()[:10]}.pkl.gz"


def _load_index(index_file: Path) -> dict[str, tuple[str, list[Chunk]]]:
    if not index_file.exists():
        return {}
    with gzip.open(index_file, "rb") as f:
        data = pickle.load(f)  # our own cache file, written by _save_index
    return data["files"] if data.get("version") == INDEX_VERSION else {}


def _save_index(index_file: Path, files: dict[str, tuple[str, list[Chunk]]]):
    index_file.parent.mkdir(parents=True, exist_ok=True)
    temp = index_file.with_suffix(".tmp")
    with gzip.open(temp, "wb", compresslevel=1) as f:  # level 1: 6x faster save than the default 9 for a 20% bigger file
        pickle.dump({"version": INDEX_VERSION, "files": files}, f)
    temp.replace(index_file)  # write then rename: a crash mid-save never leaves a half-written index


class Searcher:
    def __init__(self, embedder: Embedder, method: str = "hybrid", bm25_windows: bool = True,
                 skip_examples: bool = True):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")
        self.embedder = embedder
        self.method = method
        self.bm25_windows = bm25_windows
        self.skip_examples = skip_examples
        # id(chunk) -> (chunk, one word list per BM25 document). Tokenizing is the slow part of
        # BM25, and the eval searches many versions of a repo that share most chunks. The chunk
        # itself is kept in the value so it stays alive and its id() can't be reused by another.
        self._tokens: dict[int, tuple[Chunk, list[list[str]]]] = {}

    def search(self, chunks: list[Chunk], query: str) -> tuple[list[Chunk], np.ndarray]:
        """Score every code chunk for the query (docs and configs are left to search_docs).
        Returns the chunks actually searched (examples may be dropped) and one score per chunk,
        higher = more relevant."""
        chunks = [c for c in chunks if c.kind != "text"]
        if self.skip_examples:
            chunks = [c for c in chunks if not is_example_file(c.file_path) or named_in(query, c.file_path)]
        return self._score(chunks, query)

    def search_docs(self, chunks: list[Chunk], query: str) -> tuple[list[Chunk], np.ndarray]:
        """Score only the docs and config chunks, against each other. Nothing is skipped here:
        under doc/ they are real answers (29 changed files in 300 mined fixes)."""
        return self._score([c for c in chunks if c.kind == "text"], query)

    def _score(self, chunks: list[Chunk], query: str) -> tuple[list[Chunk], np.ndarray]:
        if not chunks:
            return [], np.array([])
        if self.method == "dense":
            return chunks, self.dense_scores(chunks, query)
        if self.method == "bm25":
            return chunks, self.bm25_scores(chunks, query)
        return chunks, reciprocal_rank_fusion(self.dense_scores(chunks, query), self.bm25_scores(chunks, query))

    def dense_scores(self, chunks: list[Chunk], query: str) -> np.ndarray:
        return self.embedder.embed_chunks(chunks) @ self.embedder.embed_query(query)

    def bm25_scores(self, chunks: list[Chunk], query: str) -> np.ndarray:
        documents, owner = [], []  # owner[i] = which chunk BM25 document i came from
        for i, chunk in enumerate(chunks):
            pieces = self._documents(chunk)
            documents.extend(pieces)
            owner.extend([i] * len(pieces))
        document_scores = BM25(documents).scores(tokenize(query))
        scores = np.full(len(chunks), -np.inf)
        np.maximum.at(scores, np.array(owner), document_scores)  # a chunk scores as its best window
        return scores

    def _documents(self, chunk: Chunk) -> list[list[str]]:
        if id(chunk) not in self._tokens:
            pieces = split_into_windows(chunk) if self.bm25_windows else [chunk]
            self._tokens[id(chunk)] = (chunk, [tokenize(chunk_text(piece)) for piece in pieces])
        return self._tokens[id(chunk)][1]
