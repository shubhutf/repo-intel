"""Second stage: a cross-encoder re-sorts the shortlist from the first-stage search.

First-stage search (dense, BM25, hybrid) is a *bi-encoder* setup: the issue and every
chunk are turned into numbers separately, then compared. That's fast enough to score
10,000 chunks, but the model never sees the two texts side by side.

A *cross-encoder* reads "issue + chunk" as one input and outputs one relevance score. It
can notice that this exact function handles the case the issue describes. It's far
slower (one full model run per pair), so it only re-sorts the top N chunks.
"""

import numpy as np

from repo_intel.chunker import Chunk
from repo_intel.embedder import chunk_text
from repo_intel.search import ranks, top_k_indices

DEFAULT_TOP_N = 100  # hybrid has the gold function in its top 100 for 81.5% of dev instances


class Reranker:
    def __init__(self, model_name: str, max_tokens: int = 512, model=None):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self._model = model  # tests pass a fake model here

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # slow import, so do it lazily

            self._model = CrossEncoder(self.model_name, device="cpu", max_length=self.max_tokens)
        return self._model

    def score(self, query: str, chunks: list[Chunk]) -> np.ndarray:
        """One relevance score per chunk. Issue + chunk together must fit in max_tokens:
        if too long, the tokenizer trims the longer of the two."""
        pairs = [(query, chunk_text(chunk)) for chunk in chunks]
        return np.asarray(self.model.predict(pairs, batch_size=16), dtype=np.float32)


def rerank(first_stage: np.ndarray, chunks: list[Chunk], query: str, reranker: Reranker,
           top_n: int = DEFAULT_TOP_N) -> np.ndarray:
    """New per-chunk scores: the top_n chunks of the first stage, in the reranker's order,
    all above every other chunk, which keep their first-stage order."""
    shortlist = top_k_indices(first_stage, top_n)
    final = -ranks(first_stage).astype(np.float64)  # the rest: -1, -2, ... keeps their order
    # The offset puts every shortlisted chunk above the rest, whatever the reranker's scale.
    final[shortlist] = 1e6 + reranker.score(query, [chunks[i] for i in shortlist])
    return final
