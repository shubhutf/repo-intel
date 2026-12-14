"""Exact vector search over chunk embeddings, ranking at the file level, and rank fusion.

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
    score: float  # higher = more relevant (cosine similarity for dense search)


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
    return rank_chunks(chunks, vectors @ query_vector, k)  # one cosine similarity per chunk


def search_files(query_vector: np.ndarray, chunks: list[Chunk], vectors: np.ndarray, k: int = 10) -> list[FileHit]:
    """The k files most relevant to the query. A file scores as high as its best chunk."""
    return rank_files(chunks, vectors @ query_vector, k)


def rank_chunks(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[ChunkHit]:
    """The k best chunks for any per-chunk scores (dense, BM25 or fused)."""
    return [ChunkHit(chunks[i], float(scores[i])) for i in top_k_indices(scores, k)]


def rank_files(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[FileHit]:
    """The k best files for any per-chunk scores. A file scores as high as its best chunk."""
    best: dict[str, FileHit] = {}
    for chunk, score in zip(chunks, scores):
        if chunk.file_path not in best or score > best[chunk.file_path].score:
            best[chunk.file_path] = FileHit(chunk.file_path, float(score), chunk)
    return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:k]


DOC_FILES_SHOWN = 3  # a short hint list: docs/configs are part of ~1 in 5 real fixes, rarely the only part

Docs = tuple[list[Chunk], np.ndarray]  # (doc chunks, their scores), from Searcher.search_docs


def format_results(chunks: list[Chunk], scores: np.ndarray, k: int = 10, docs: Docs | None = None) -> str:
    """Search results as text for an LLM or an assistant: the top files, then the top functions,
    then the docs and config files that may need a change too."""
    lines = [f"Top {k} files:"]
    for rank, hit in enumerate(rank_files(chunks, scores, k), 1):
        c = hit.best_chunk
        lines.append(f"{rank:>2}. {hit.file_path}  (best match: {c.name}, lines {c.start_line}-{c.end_line})")
    lines.append(f"\nTop {k} functions and classes:")
    for rank, hit in enumerate(rank_chunks(chunks, scores, k), 1):
        c = hit.chunk
        lines.append(f"{rank:>2}. {c.file_path}:{c.start_line}-{c.end_line}  {c.kind} {c.name}")
    doc_hits = rank_files(*docs, DOC_FILES_SHOWN) if docs else []
    if doc_hits:
        lines.append("\nDocs and config files that may need a change too:")
        for rank, hit in enumerate(doc_hits, 1):
            c = hit.best_chunk
            lines.append(f"{rank:>2}. {hit.file_path}  (best match: lines {c.start_line}-{c.end_line})")
    return "\n".join(lines)


def format_triage(chunks: list[Chunk], scores: np.ndarray, k: int = 5, link: str | None = None,
                  docs: Docs | None = None) -> str:
    """Search results as a Markdown comment for a new GitHub issue (the triage bot).

    `link`: "https://github.com/<owner>/<repo>/blob/<commit>", to turn each file into a link to
    the best-matching lines at the commit that was searched (so links don't drift as code changes).
    """
    lines = [("**Likely places to look** (found by [repo-intel](https://github.com/shubhutf/repo-intel), "
             "keyword + meaning search over this repo's code and docs, no LLM):"), ""]

    def where(hit: FileHit) -> str:
        c = hit.best_chunk
        return f"[`{hit.file_path}`]({link}/{hit.file_path}#L{c.start_line}-L{c.end_line})" if link else f"`{hit.file_path}`"

    for rank, hit in enumerate(rank_files(chunks, scores, k), 1):
        c = hit.best_chunk
        what = "top-level code" if c.kind == "module" else f"`{c.name}`"  # a module chunk's name is the path
        lines.append(f"{rank}. {where(hit)}: best match {what} (lines {c.start_line}-{c.end_line})")
    doc_hits = rank_files(*docs, DOC_FILES_SHOWN) if docs else []
    if doc_hits:
        lines += ["", "Docs and config files that may need a change too:"]
        lines += [f"- {where(hit)} (lines {hit.best_chunk.start_line}-{hit.best_chunk.end_line})" for hit in doc_hits]
    lines += ["", ("<sub>A starting point, not an answer: on held-out SWE-bench Lite issues the right file "
              "was in the top 3 for 77% of issues. Test files are not searched.</sub>")]
    return "\n".join(lines)


def ranks(scores: np.ndarray) -> np.ndarray:
    """Rank of each item, 1 = highest score. Ties share the best rank: rank = 1 + how many
    items score strictly higher. (BM25 gives thousands of chunks exactly 0; their order
    must not depend on luck.)"""
    ascending_negated = np.sort(-scores)  # -scores sorted ascending = scores sorted descending
    return np.searchsorted(ascending_negated, -scores, side="left") + 1


RRF_K = 60  # from the original Reciprocal Rank Fusion paper (Cormack et al., 2009); not tuned


def reciprocal_rank_fusion(*score_lists: np.ndarray, k: int = RRF_K) -> np.ndarray:
    """Combine several rankings of the same chunks into one: score = sum of 1 / (k + rank).

    Only ranks are used, never raw scores, so it doesn't matter that cosine scores sit
    in 0.6-0.8 while BM25 scores run 0-40: no rescaling, no weights to tune. A chunk
    ranked high by either method gets a big boost; being first in one list and 500th in
    the other still beats being 50th in both.
    """
    return sum(1.0 / (k + ranks(scores)) for scores in score_lists)
