"""
HyDE - Hypothetical Document Embeddings.

Recebe a query coloquial do usuario e pede ao LLM local (Ollama) que
"alucine" um paragrafo no estilo de manual medico tecnico. Esse
documento ficticio passa a ser a ancora geometrica usada para a busca
no HNSW - a logica e que o documento hipotetico, escrito em jargao,
fica muito mais proximo dos textos reais do corpus do que a query
coloquial original.
"""

from __future__ import annotations

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:1b"

_PROMPT_TEMPLATE = (
    "Voce e um trecho de um manual medico tecnico em portugues. "
    "Reescreva o sintoma do paciente abaixo como um paragrafo curto "
    "(2 a 3 frases) usando exclusivamente terminologia medica formal, "
    "como apareceria em um manual de referencia. Nao inclua disclaimers, "
    "perguntas, recomendacoes de procurar medico, nem orientacoes ao "
    "paciente. Responda apenas com o paragrafo tecnico.\n\n"
    "Sintoma do paciente: {query}\n\n"
    "Paragrafo do manual:"
)


class OllamaUnavailableError(RuntimeError):
    pass


def generate_hypothetical_document(
    query: str,
    model: str = DEFAULT_MODEL,
    timeout: int = 120,
) -> str:
    prompt = _PROMPT_TEMPLATE.format(query=query.strip())
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3, "num_gpu": 0},
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise OllamaUnavailableError(
            "Ollama nao esta acessivel em http://localhost:11434. "
            "Execute `ollama serve` em outro terminal e garanta que o "
            f"modelo `{model}` esteja puxado (`ollama pull {model}`)."
        ) from exc

    data = response.json()
    text = data.get("response", "").strip()
    if not text:
        raise RuntimeError(f"Ollama retornou resposta vazia: {data!r}")
    return text
