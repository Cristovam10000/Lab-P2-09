"""
Funil largo: busca aproximada Top-K no indice HNSW.

Como o indice foi construido com METRIC_INNER_PRODUCT e os vetores
chegam L2-normalizados, o score retornado e a similaridade de cosseno
no intervalo [-1, 1].
"""

from __future__ import annotations

import faiss
import numpy as np


def retrieve_top_k(
    index: faiss.IndexHNSWFlat,
    query_vector: np.ndarray,
    k: int = 10,
) -> list[tuple[int, float]]:
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
    if query_vector.dtype != np.float32:
        query_vector = query_vector.astype(np.float32)

    scores, ids = index.search(query_vector, k)
    return [(int(idx), float(score)) for idx, score in zip(ids[0], scores[0]) if idx != -1]
