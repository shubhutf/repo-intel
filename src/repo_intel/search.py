"""Exact vector search over chunk embeddings, plus ranking at the file level.

All vectors are unit length (the embedder normalizes them), so cosine similarity is
just a dot product, and scoring every chunk is one matrix-vector multiplication.
Brute force is exact and takes milliseconds at our scale (thousands to tens of
thousands of chunks); an approximate index (FAISS, a vector DB) only pays off at
hundreds of thousands or millions of vectors.
"""

from dataclasses import dataclass

import numpy as np

from repo_intel.chunker import Chunk


@dataclass
class ChunkHit:
    chunk: Chunk
    score: float  # cosine similarity, -1..1 (higher = more similar)


@dataclass
class FileHit:
    file_path: str
    score: float  # the best score of any chunk in this file
    best_chunk: Chunk  # the chunk that gave that score


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, best first.

    argpartition finds the k best in O(n) (quickselect, like C++ nth_element),
    then only those k get sorted: O(n + k log k) instead of O(n log n).
    """
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    best_k = np.argpartition(-scores, k - 1)[:k]  # the k best, in no particular order
    return best_k[np.argsort(-scores[best_k])]  # sort just those k


def search_chunks(query_vector: np.ndarray, chunks: list[Chunk], vectors: np.ndarray, k: int = 10) -> list[ChunkHit]:
    """The k chunks most similar to the query."""
    scores = vectors @ query_vector  # one cosine similarity per chunk
    return [ChunkHit(chunks[i], float(scores[i])) for i in top_k_indices(scores, k)]


def search_files(query_vector: np.ndarray, chunks: list[Chunk], vectors: np.ndarray, k: int = 10) -> list[FileHit]:
    """The k files most relevant to the query. A file scores as high as its best chunk."""
    scores = vectors @ query_vector
    best: dict[str, FileHit] = {}
    for chunk, score in zip(chunks, scores):
        if chunk.file_path not in best or score > best[chunk.file_path].score:
            best[chunk.file_path] = FileHit(chunk.file_path, float(score), chunk)
    return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:k]
