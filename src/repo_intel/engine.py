"""The one search pipeline. The CLI, the MCP server (later) and the eval all call this,
so the number we measure is the number users get.

  index_repo(root)                -> every source chunk of a repo (test files skipped)
  Searcher(embedder).search(...)  -> the chunks that were searched + one score per chunk

What happens for one query (each step was measured on the dev split, see EXPERIMENTS.md):
  1. Drop example/tutorial/doc scripts, unless the query names the file.   (Day 9)
  2. Dense score: cosine similarity of chunk and query embeddings.          (Day 6)
  3. BM25 score: keyword match; a long chunk scores as its best window.     (Days 7, 9)
  4. Fuse the two rankings with Reciprocal Rank Fusion.                     (Day 7)
The flags exist only so the eval can switch a step off and measure what it was worth;
the defaults are the production pipeline.
"""

from pathlib import Path

import numpy as np

from repo_intel.bm25 import BM25, tokenize
from repo_intel.chunker import Chunk, chunk_repo, is_example_file, is_test_file, named_in, split_into_windows
from repo_intel.embedder import Embedder, chunk_text
from repo_intel.search import reciprocal_rank_fusion

METHODS = ("dense", "bm25", "hybrid")


def index_repo(root: str | Path) -> list[Chunk]:
    """Every source chunk under `root`, without test files (they are decoys for "where is the fix")."""
    return [chunk for chunk in chunk_repo(root) if not is_test_file(chunk.file_path)]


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
        """Score every chunk for the query. Returns the chunks actually searched (examples
        may be dropped) and one score per chunk, higher = more relevant."""
        if self.skip_examples:
            chunks = [c for c in chunks if not is_example_file(c.file_path) or named_in(query, c.file_path)]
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
