"""
Pipeline RAG end-to-end: HyDE -> HNSW Top-10 -> Cross-Encoder Top-3.

Execucao:
    python main.py
    python main.py "sua query coloquial aqui"

Requisitos:
    - Ollama rodando em http://localhost:11434
    - Modelo llama3.1:8b puxado (`ollama pull llama3.1:8b`)
"""

from __future__ import annotations

import sys
import textwrap

import gc

from data.manuais import MANUAIS
from src.embeddings import encode, release_embedder
from src.hyde import OllamaUnavailableError, generate_hypothetical_document
from src.index import build_hnsw_index
from src.rerank import rerank
from src.retrieve import retrieve_top_k

DEFAULT_QUERY = "dor de cabeca latejante e luz incomodando"

# Hiperparametros HNSW (ver README - secao "HNSW: M, ef_construction e memoria")
M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 64

TOP_K_RETRIEVE = 10
TOP_N_RERANK = 3


def _hr(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def _format_snippet(text: str, width: int = 100) -> str:
    return textwrap.shorten(text, width=width, placeholder=" [...]")


def main(query: str) -> None:
    _hr("PASSO 1 - Indexacao HNSW")
    print(f"Corpus: {len(MANUAIS)} fragmentos de manuais medicos (PT-BR).")
    doc_vectors = encode(MANUAIS)
    print(f"Vetores dos documentos: shape={doc_vectors.shape}, dtype={doc_vectors.dtype}")
    index = build_hnsw_index(
        doc_vectors,
        M=M,
        ef_construction=EF_CONSTRUCTION,
        ef_search=EF_SEARCH,
    )

    _hr("PASSO 2 - HyDE (Query Transformation)")
    print(f"Query original (coloquial): {query!r}")
    try:
        hypothetical_doc = generate_hypothetical_document(query)
    except OllamaUnavailableError as exc:
        print(f"[ERRO] {exc}")
        sys.exit(1)
    print("\nDocumento hipotetico gerado pelo LLM (ancora geometrica):")
    print(textwrap.fill(hypothetical_doc, width=78, initial_indent="  ", subsequent_indent="  "))

    hyde_vector = encode([hypothetical_doc])

    _hr("PASSO 3 - Retrieve Top-10 (HNSW + cosseno)")
    top_k = retrieve_top_k(index, hyde_vector, k=TOP_K_RETRIEVE)
    print(f"Top-{TOP_K_RETRIEVE} candidatos recuperados (funil largo):\n")
    for rank, (doc_id, score) in enumerate(top_k, start=1):
        snippet = _format_snippet(MANUAIS[doc_id])
        print(f"  [{rank:2d}] id={doc_id:2d}  cos={score:+.4f}  {snippet}")

    release_embedder()
    gc.collect()

    _hr("PASSO 4 - Rerank Top-3 (Cross-Encoder)")
    print("Re-ranking dos 10 candidatos usando a QUERY ORIGINAL "
          "(nao o documento HyDE).\n")
    candidates = [(doc_id, MANUAIS[doc_id]) for doc_id, _ in top_k]
    top_n = rerank(query, candidates, top_n=TOP_N_RERANK)

    print(f"Top-{TOP_N_RERANK} finais que seriam injetados no contexto do LLM gerador:\n")
    for rank, (doc_id, score, text) in enumerate(top_n, start=1):
        print(f"  [#{rank}] id={doc_id:2d}  cross-encoder score={score:+.4f}")
        print(textwrap.fill(text, width=74, initial_indent="        ", subsequent_indent="        "))
        print()


if __name__ == "__main__":
    user_query = " ".join(sys.argv[1:]).strip() or DEFAULT_QUERY
    main(user_query)
