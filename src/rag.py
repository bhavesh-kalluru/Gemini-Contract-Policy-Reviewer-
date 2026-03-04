from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RAGIndex:
    chunks: List[str]
    vectorizer: TfidfVectorizer
    matrix: np.ndarray


def build_index(chunks: List[str]) -> RAGIndex:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=60000,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(chunks)
    return RAGIndex(chunks=chunks, vectorizer=vectorizer, matrix=matrix)


def retrieve(index: RAGIndex, query: str, k: int = 6) -> List[Tuple[int, float, str]]:
    qv = index.vectorizer.transform([query])
    sims = cosine_similarity(qv, index.matrix).flatten()
    if sims.size == 0:
        return []
    top = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i]), index.chunks[int(i)]) for i in top]
