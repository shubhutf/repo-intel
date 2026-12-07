"""BM25 keyword search over chunks: rewards chunks that contain the query's words, most of all rare ones.

Dense search matches meaning but reads only the first 512 tokens of a chunk and can miss
exact names. BM25 reads the whole chunk and loves exact, rare words like
FILE_UPLOAD_PERMISSIONS. The two fail differently, which is why we combine them.

Score of a chunk for a query = sum over the query's distinct words w of
    idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_length / average_length))
- tf: how often w appears in the chunk. More is better, but with diminishing returns (k1).
- idf(w): high for rare words, near 0 for words in almost every chunk ("self", "return").
- the length part (b): a long chunk mentions everything a bit, so its counts are discounted.
"""

import math
import re
from collections import Counter

import numpy as np

# Common English words that carry no information about where code lives.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with", "i", "we", "you", "when", "what", "which",
}

WORD = re.compile(r"[A-Za-z0-9_]+")
# Split points inside an identifier: underscores, and case changes ("getUser" -> get|User,
# "HTTPResponse" -> HTTP|Response).
SUBWORD = re.compile(r"_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """Code-aware words: FILE_UPLOAD_PERMISSIONS -> file, upload, permissions, file_upload_permissions.

    The parts let "upload permissions" in an issue match the identifier; the whole
    identifier is kept too, because an exact name match is the strongest evidence.
    """
    tokens = []
    for word in WORD.findall(text):
        parts = [part.lower() for part in SUBWORD.split(word) if part]
        tokens.extend(parts)
        if len(parts) > 1:
            tokens.append(word.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS and not t.isdigit()]


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.2, b: float = 0.75):
        """`documents`: one token list per chunk. k1 and b are the standard defaults (not tuned)."""
        self.k1, self.b = k1, b
        self.lengths = np.array([len(doc) for doc in documents], dtype=np.float32)
        self.average_length = float(self.lengths.mean()) if len(documents) else 0.0

        # Inverted index: word -> which chunks contain it, and how often.
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, doc in enumerate(documents):
            for word, count in Counter(doc).items():
                ids, counts = postings.setdefault(word, ([], []))
                ids.append(doc_id)
                counts.append(count)
        n = len(documents)
        self.index = {
            word: (np.array(ids), np.array(counts, dtype=np.float32), math.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5)))
            for word, (ids, counts) in postings.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        """One score per chunk (0 if it shares no word with the query)."""
        scores = np.zeros(len(self.lengths), dtype=np.float32)
        for word in set(query):
            if word not in self.index:
                continue
            ids, tf, idf = self.index[word]
            length_norm = 1 - self.b + self.b * self.lengths[ids] / self.average_length
            scores[ids] += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        return scores
