"""A small BM25 (Okapi) index used by the in-memory store and the evaluation harness."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_len: list[int] = []

    def __len__(self) -> int:
        return len(self._doc_len)

    def add(self, tokens: list[str]) -> int:
        doc_index = len(self._doc_len)
        self._doc_len.append(len(tokens))
        for term, tf in Counter(tokens).items():
            self._postings[term].append((doc_index, tf))
        return doc_index

    def idf(self, term: str) -> float:
        n = len(self._doc_len)
        df = len(self._postings.get(term, ()))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        n = len(self._doc_len)
        scores = np.zeros(n, dtype=np.float64)
        if n == 0:
            return scores
        doc_len = np.asarray(self._doc_len, dtype=np.float64)
        avgdl = doc_len.mean() or 1.0
        norm = self.k1 * (1.0 - self.b + self.b * doc_len / avgdl)
        for term in set(query_tokens):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            idx = np.fromiter((p[0] for p in postings), dtype=np.int64, count=len(postings))
            tf = np.fromiter((p[1] for p in postings), dtype=np.float64, count=len(postings))
            scores[idx] += idf * tf * (self.k1 + 1.0) / (tf + norm[idx])
        return scores
