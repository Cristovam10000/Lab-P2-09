"""
Funil fino: re-ranking com Cross-Encoder.

Diferente do bi-encoder do Passo 3 (que codifica query e documento
separadamente e compara vetores), o cross-encoder recebe o par
[CLS] query [SEP] documento em uma unica passagem pelo transformer
e devolve um score de atencao profunda. E mais caro, por isso so e
aplicado aos top-K do funil largo - nao ao corpus inteiro.

IMPORTANTE: o re-rank usa a query ORIGINAL do usuario, nao o
documento hipotetico do HyDE. O HyDE so serve como ancora geometrica
da busca rapida.
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model: CrossEncoder | None = None


def get_cross_encoder() -> CrossEncoder:
    global _model
    if _model is None:
        print(f"[rerank] Carregando cross-encoder {CROSS_ENCODER_MODEL_NAME}...")
        _model = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    return _model


def rerank(
    query: str,
    candidates: list[tuple[int, str]],
    top_n: int = 3,
) -> list[tuple[int, float, str]]:
    if not candidates:
        return []

    model = get_cross_encoder()
    pairs = [(query, text) for _, text in candidates]
    scores = model.predict(pairs)

    enriched = [
        (doc_id, float(score), text)
        for (doc_id, text), score in zip(candidates, scores)
    ]
    enriched.sort(key=lambda item: item[1], reverse=True)
    return enriched[:top_n]
