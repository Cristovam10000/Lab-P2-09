"""
Construcao do indice HNSW (Hierarchical Navigable Small World) no FAISS.

Hiperparametros expostos:
- M: numero maximo de conexoes por no nas camadas do grafo.
- ef_construction: tamanho da lista dinamica de candidatos durante o build.
- ef_search: tamanho da lista dinamica de candidatos durante a busca.

Como os vetores chegam aqui ja L2-normalizados (ver src/embeddings.py),
usamos METRIC_INNER_PRODUCT - o que equivale a cosseno em vetores unitarios.
"""

from __future__ import annotations

import faiss
import numpy as np


def build_hnsw_index(
    vectors: np.ndarray,
    M: int = 16,
    ef_construction: int = 200,
    ef_search: int = 64,
) -> faiss.IndexHNSWFlat:
    if vectors.dtype != np.float32:
        vectors = vectors.astype(np.float32)

    dim = vectors.shape[1]
    index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search

    print(
        f"[index] Construindo HNSW (dim={dim}, N={vectors.shape[0]}, "
        f"M={M}, ef_construction={ef_construction}, ef_search={ef_search})..."
    )
    index.add(vectors)
    print(f"[index] Indice construido. ntotal={index.ntotal}")
    return index
