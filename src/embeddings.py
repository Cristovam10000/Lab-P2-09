"""
Bi-encoder responsavel por transformar textos em vetores densos
normalizados (L2). A normalizacao e o ponto-chave: com vetores
unitarios, o produto interno usado pelo FAISS equivale a similaridade
de cosseno, sem precisar de uma metrica especial.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_model: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[embeddings] Carregando modelo {EMBEDDING_MODEL_NAME}...")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def release_embedder() -> None:
    global _model
    _model = None


def encode(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)
