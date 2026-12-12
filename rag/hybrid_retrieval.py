"""Deterministic lexical retrieval and reciprocal-rank fusion for small corpora.

Scores from BM25 and cosine are deliberately not mixed: their scales are not
comparable. RRF combines ranks, and is not a probability or confidence score.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
import unicodedata
from typing import Iterable, Sequence

import numpy as np

_STOP = frozenset("a an and are as at be by can could do does for how i in is it me of on or that the this to was were what when where which who will with would you".split())


def terms(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [word for word in re.findall(r"[^\W_]+", text) if word not in _STOP]


class BM25:
    """Okapi BM25 using positive Robertson IDF; no external service needed."""

    def __init__(self, documents: Sequence[str], *, k1: float = 1.2, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
        self.size = len(documents)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for index, text in enumerate(documents):
            counts = Counter(terms(text))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                postings[term].append((index, count))
        self.postings = dict(postings)
        self.k1 = k1
        average = float(np.mean(lengths)) if lengths else 0.0
        self.norm = k1 * (1 - b + b * np.asarray(lengths, dtype=np.float64) / (average or 1.0))

    def rank(self, query: str) -> list[int]:
        scores = np.zeros(self.size, dtype=np.float64)
        for term in sorted(set(terms(query))):
            posting = self.postings.get(term)
            if not posting:
                continue
            docs, counts = np.asarray(posting, dtype=np.int64).T
            idf = math.log1p((self.size - len(posting) + 0.5) / (len(posting) + 0.5))
            scores[docs] += idf * counts * (self.k1 + 1) / (counts + self.norm[docs])
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]


def reciprocal_rank_fusion(
    dense: Sequence[int], sparse: Sequence[int], *, constant: int = 10, depth: int = 20
) -> list[tuple[int, float]]:
    """Fuse ranked IDs; break ties by dense rank then corpus order."""
    if constant <= 0 or depth <= 0:
        raise ValueError("RRF constant and depth must be positive")
    scores: dict[int, float] = defaultdict(float)
    dense_positions = {int(i): rank for rank, i in enumerate(dense[:depth], 1)}
    for ranking in (dense[:depth], sparse[:depth]):
        for rank, index in enumerate(ranking, 1):
            scores[int(index)] += 1.0 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], dense_positions.get(item[0], depth + 1), item[0]))
