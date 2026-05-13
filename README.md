# Lab P2-09 — Pipeline RAG (HNSW + HyDE + Cross-Encoder)

Pipeline de **Retrieval-Augmented Generation** em Python para um assistente
de busca em manuais médicos privados. O sistema intercepta uma query
coloquial do paciente (ex: *"dor de cabeça latejante e luz incomodando"*),
usa um LLM para gerar uma **ponte semântica via HyDE**, faz uma busca
rápida em um **grafo HNSW** e refina o resultado com um **Cross-Encoder**.

---

## Integridade Acadêmica e Uso de IA

**Partes geradas/complementadas com IA, revisadas e validadas por Cristóvam.**

Este trabalho teve auxílio de IA em partes do desenvolvimento e da
documentação, com revisão manual antes da entrega.

**Onde a IA foi usada:**

- esboço inicial dos módulos `src/embeddings.py`, `src/index.py`,
  `src/hyde.py`, `src/retrieve.py` e `src/rerank.py`;
- redação dos 20 fragmentos fictícios em `data/manuais.py` no estilo de
  manual médico técnico (explicitamente autorizado pelo enunciado:
  *"você pode gerar isso com IA, focando em jargões"*);
- ajuste das chamadas de `sentence-transformers`, `faiss-cpu` e da API
  HTTP do Ollama para as versões e convenções esperadas;
- redação do README, principalmente das seções de execução, análise dos
  hiperparâmetros HNSW (`M`, `ef_construction`) e troubleshooting;
- apoio na explicação do papel do HyDE como âncora geométrica e da
  diferença entre bi-encoder e cross-encoder.

**O que foi revisado ou definido manualmente:**

- a escolha de stack: `sentence-transformers/all-MiniLM-L6-v2` (local) +
  FAISS `IndexHNSWFlat` + Ollama `llama3.1:8b` + cross-encoder
  `ms-marco-MiniLM-L-6-v2`;
- a decisão de manter dataset e queries em **português (saúde)** em vez
  de inglês, mesmo cientes da qualidade reduzida dos modelos em PT-BR;
- a escolha de hiperparâmetros HNSW (`M=16`, `ef_construction=200`,
  `ef_search=64`) coerentes com a literatura do paper original;
- a decisão de usar `METRIC_INNER_PRODUCT` com vetores L2-normalizados,
  em vez de uma métrica de cosseno explícita do FAISS;
- a decisão de reaplicar o re-rank usando a **query original**, e não o
  documento HyDE — ponto sutil que altera o comportamento do pipeline;
- a estrutura modular `.py` (em vez de notebook único), pensada para
  versionar com tag `v1.0` no GitHub;
- a execução local do pipeline e a validação dos resultados (top-3 deve
  retornar o fragmento sobre cefaleia/migrânea para a query de exemplo).

Assim, o projeto usa IA como ferramenta de apoio, mas as decisões finais,
execução, revisão e responsabilidade pela entrega são minhas.

---

## Arquitetura do pipeline

```
  query coloquial
        │
        ▼
  ┌─────────────┐
  │  HyDE (LLM) │  ─►  documento hipotético em jargão técnico
  └─────────────┘
        │
        ▼
  ┌──────────────┐
  │  bi-encoder  │  ─►  vetor L2-normalizado (384 dims)
  └──────────────┘
        │
        ▼
  ┌────────────────┐
  │  FAISS HNSW    │  ─►  Top-10 candidatos (funil largo, ~O(log N))
  └────────────────┘
        │
        ▼
  ┌────────────────────┐
  │  Cross-Encoder     │  ─►  Top-3 finais reordenados (funil fino)
  │  (query original)  │
  └────────────────────┘
        │
        ▼
  contexto para o LLM gerador
```

| Etapa | Componente | Modelo / Lib |
|---|---|---|
| HyDE | LLM local | Ollama `llama3.1:8b` |
| Embedding | Bi-encoder | `sentence-transformers/all-MiniLM-L6-v2` (384 dims) |
| Índice | Vector DB | FAISS `IndexHNSWFlat` (cosseno via inner product) |
| Re-rank | Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

---

## Estrutura

```
Lab P2-09/
├── README.md
├── requirements.txt
├── main.py                  # Pipeline end-to-end + prints exigidos
├── data/
│   └── manuais.py           # 20 fragmentos PT-BR de manuais médicos (simulados)
└── src/
    ├── embeddings.py        # Bi-encoder + L2 norm
    ├── index.py             # FAISS HNSW (M, ef_construction, ef_search)
    ├── hyde.py              # Cliente HTTP Ollama
    ├── retrieve.py          # Top-10 inner product (= cosseno)
    └── rerank.py            # Cross-encoder predict → Top-3
```

---

## Como rodar

### 1. Pré-requisitos

- Python 3.10+
- [Ollama](https://ollama.com/) instalado e rodando em `http://localhost:11434`

### 2. Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# em outro terminal
ollama serve
ollama pull llama3.1:8b
```

### 3. Execução

```powershell
# Query padrão (cefaleia/migrânea)
python main.py

# Query customizada
python main.py "estou com queimacao no estomago depois que como"
```

A saída no console mostra, em sequência:

1. Construção do índice HNSW (parâmetros usados).
2. Documento hipotético gerado pelo LLM.
3. Top-10 candidatos do HNSW com scores de cosseno.
4. Top-3 finais reordenados pelo Cross-Encoder.

---

## Tarefa analítica — HNSW: `M`, `ef_construction` e memória

> **Pergunta do enunciado:** como os hiperparâmetros de arquitetura do HNSW
> (`M` e `ef_construction`) afetam o consumo de memória RAM em comparação
> com uma busca KNN exata?

### `M` — fan-out por nó

`M` é o **número máximo de conexões (arestas)** que cada nó tem nas
camadas superiores do grafo (a camada base permite até `2·M` conexões,
detalhe interno do FAISS). Esse parâmetro impacta diretamente a RAM:

- Cada nó armazena uma lista de IDs de vizinhos (~4 bytes por ponteiro).
- Custo extra do grafo: aproximadamente `O(N · M · 4 bytes)` **além** dos vetores em si.
- `M` típico: 16 (default). Subir para 32 ou 64 melhora recall mas dobra/quadruplica essa parcela.

### `ef_construction` — qualidade durante o build

`ef_construction` controla o **tamanho da lista dinâmica de candidatos**
durante a inserção de cada novo nó no grafo.

- **Não aumenta o tamanho do índice em RAM.** É um buffer temporário
  durante o build.
- Aumenta o **tempo de construção** e a **qualidade do grafo** (recall mais alto).
- Valores comuns: 100–400.

### Comparação com KNN exato (FAISS `IndexFlat*`)

| Aspecto | KNN exato (Flat) | HNSW |
|---|---|---|
| Vetores em RAM | `N · dim · 4 bytes` | `N · dim · 4 bytes` |
| Grafo em RAM | — | `~N · M · 4 bytes` |
| **RAM total** | **menor** | **maior** (grafo + vetores) |
| Custo da busca | `O(N · dim)` por query | `~O(log N)` por query |
| Recall | 100% (exato) | <100% (controlado por `ef_search`) |

### Conclusão

HNSW **paga RAM extra** (proporcional a `N · M`) **para comprar busca sublinear**.
`ef_construction` melhora a qualidade do grafo sem ônus permanente de
memória só custa tempo de indexação. Para corpora pequenos (como os
20 fragmentos deste laboratório), KNN exato seria mais econômico em
RAM; para corpora com milhões de documentos, HNSW se torna inevitável
porque um scan linear não cabe no orçamento de latência por query.

Neste projeto usamos `M=16`, `ef_construction=200`, `ef_search=64`
valores conservadores e suficientes para 20 documentos. Ajustar
`M=32`/`ef_search=128` produziria recall ainda mais alto, mas seria
exagero para este corpus.

---

## Por que o pipeline funciona (intuição)

A query coloquial *"dor de cabeça latejante e luz incomodando"* tem
**baixa similaridade de cosseno direta** com o fragmento técnico
*"cefaleia pulsátil unilateral... fotofobia e fonofobia"*. O paciente e
o manual usam vocabulários disjuntos palavras como *"latejante"* e
*"luz incomodando"* não aparecem no corpus.

- **HyDE** corrige isso pedindo ao LLM para reescrever a query no jargão
  esperado. O documento hipotético (mesmo que clinicamente impreciso)
  fica **geometricamente próximo** do fragmento real.
- **HNSW** filtra rapidamente os 10 candidatos mais próximos do vetor HyDE.
- **Cross-Encoder** então recebe a query *original* + cada candidato em
  uma única passagem pelo transformer, gerando um score de atenção
  profunda. Como ele lê os dois textos juntos, captura nuances que o
  bi-encoder perde — corrigindo eventuais erros do funil largo.

---

## Caveats e limitações conhecidas

1. **Idioma dos modelos.** `all-MiniLM-L6-v2` e `ms-marco-MiniLM-L-6-v2`
   foram treinados em inglês. Funcionam em PT-BR via tokenização subword,
   mas com qualidade reduzida o cross-encoder pode reordenar os
   documentos de forma semanticamente incorreta para queries em português
   (comportamento observado na execução real do projeto). Upgrade trivial:
   trocar o bi-encoder por `paraphrase-multilingual-MiniLM-L12-v2`
   (mesma API, mesmas dimensões).

2. **Gerenciamento de memória entre Passo 3 e Passo 4.** Carregar o
   bi-encoder (Passo 1) e depois o cross-encoder (Passo 4) no mesmo
   processo pode esgotar a memória disponível, causando o erro do Windows
   `O arquivo de paginação é muito pequeno para que esta operação seja
   concluída`. Para contornar isso, o `main.py` libera explicitamente o
   bi-encoder da memória logo após o Passo 3 antes de carregar o
   cross-encoder:
   ```python
   release_embedder()   # zera a referência global em src/embeddings.py
   gc.collect()         # força o coletor de lixo do Python a liberar a RAM
   ```
   Essa liberação é segura porque após o Passo 3 o bi-encoder não é mais
   necessário: os vetores já estão indexados e o vetor HyDE já foi calculado.

3. **Persistência.** O índice é reconstruído a cada execução. Para 20
   documentos isso é instantâneo; em produção usaríamos `faiss.write_index`.



---

## Versionamento e entrega

- Repositório no GitHub com tag obrigatória **`v1.0`** (Contrato Pedagógico).
- Link postado na plataforma iCEV Digital.
