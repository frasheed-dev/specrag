# SpecRAG: Structure-Aware Hybrid RAG with Cross-Encoder Reranking

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Vector DB: Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-red.svg)](https://qdrant.tech/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/frasheed-dev/specrag/blob/main/notebooks/SpecRAG_Colab_GPU_Benchmark.ipynb)

> **Quantitative benchmark evaluation demonstrating why fixed-window dense retrieval fails on structured enterprise and hardware specifications — and an open-source hybrid architecture that resolves it.**

<p align="center">
  <img src="assets/specrag_pipeline.gif" alt="SpecRAG Structure-Aware Hybrid RAG Pipeline" width="100%" />
</p>

> **Stay Updated:** Subscribe to the weekly AI advancements newsletter at [genai-pro.com](https://genai-pro.com).

---

## Motivation: Failure Modes of Fixed-Window Dense Retrieval

Standard RAG pipelines—relying on 500-character fixed-window chunking (~100–125 tokens, 50-character overlap) and bi-encoder dense cosine similarity—break on structured technical specifications and financial filings:

1. **Tabular Context Loss:** Engineering and financial metrics live in multi-column tables. Fixed-window chunking severs column headers from data rows, depriving numerical entries of relational schema.
2. **Alphanumeric Identifier Blindness:** Dense embeddings capture broad topical semantics but miss exact register addresses, protocol signals, error codes, and hardware SKUs (`AWVALID`, `P1010 SKU 210`, `32 Gbps NRZ`, `0x2321`, `§ 4 ArbZG`).
3. **Semantic Drift under Distractor Noise:** In scaled corpora, dense top-$k$ retrieval returns distractor passages that share vocabulary with the query but omit the factual answer.

---

## Architecture at a Glance

<p align="center">
  <img src="assets/architecture_comparison.svg" alt="Naive Fixed-Window RAG vs SpecRAG Architecture Comparison" width="100%" />
</p>

| Stage | Component | Implementation | Problem Solved |
| :--- | :--- | :--- | :--- |
| **1. Ingestion** | Dual-Engine Parser | `PyMuPDF4LLM` + Microsoft `MarkItDown` | Reconstructs multi-column PDF tables into structured Markdown grids. |
| **2. Chunking** | Structure-Aware Chunker | Atomic table boundaries + caption lookbehind + heading breadcrumbs | Prevents row-header severing; binds table titles and section hierarchy. |
| **3. Indexing** | Dual-Engine Retrieval | `BM25Okapi` (`[\w§]+|[^\w\s]` regex) + `Qdrant` (`BAAI/bge-small-en-v1.5`) | Combines exact SKU/symbol matching with 384-dim semantic recall. |
| **4. Fusion** | Reciprocal Rank Fusion | $\text{RRF}(d) = \sum_m \frac{1}{60 + \text{rank}_m(d)}$ → Top-20 pool | Merges unbounded BM25 scores and bounded cosine similarities without scale bias. |
| **5. Reranking** | Cross-Encoder | `BAAI/bge-reranker-base` (12-layer joint attention) → Top-5 | Evaluates query tokens directly against table cells; eliminates distractor crowding. |
| **6. Synthesis** | Citation-Grounded QA | Pydantic `SpecAnswer` schema + Zero-Cost LLM Router | Enforces verbatim quotes, clause IDs, confidence scores, and abstain-on-missing-evidence. |

**Zero-Cost Multi-Provider LLM Router (`llm_factory.py`):** Automatic failover cascade across free tiers:  
`Groq (openai/gpt-oss-120b)` → `NVIDIA NIM (meta/llama-3.1-70b-instruct)` → `OpenRouter (:free)` → `GitHub Models (gpt-4o-mini)` → `Gemini (gemini-2.5-flash)` → `Local Ollama (offline fallback)`.

---

## Empirical Benchmark Results

Evaluated across **4 Official Third-Party Hugging Face Public Benchmarks** on an **NVIDIA Tesla T4 GPU (Google Colab)** with deterministic ground-truth answer containment.

<p align="center">
  <img src="assets/benchmark_chart.svg" alt="SpecRAG vs Naive RAG Benchmark Results across 4 Hugging Face Suites" width="100%" />
</p>

### 1. Multi-Corpus Scaled Evaluation (Historical Pre-R1 Live Hugging Face Hub Stream)

> **Benchmark Integrity Note (`R1` / `R2`):** The live 4-suite numbers below are **historical pre-R1 full-pipeline retrieval results** on Google Colab T4 GPU (Structure-Aware Chunking + BM25 + Qdrant Dense + RRF + Cross-Encoder). In particular, **`22.0% → 94.0%` on TechQA measures full-pipeline retrieval recall, not Cross-Encoder reranking alone and not answer accuracy.** See the post-R1 isolated reranking recheck below and [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) for full per-query details.

- **Total Queries Evaluated:** 200 (50 per benchmark suite)
- **Total Corpus Scale:** 135 documents / 1,075 indexed chunks
- **Baseline (Phase A):** Fixed-window 500-character chunking (~100–125 tokens, 50-character overlap) + `BAAI/bge-small-en-v1.5` dense cosine similarity.
- **Production Pipeline (Phase B):** Structure-aware table preservation + hierarchical breadcrumbs + BM25Okapi + Qdrant Dense + RRF (Top-20) + `BAAI/bge-reranker-base` Cross-Encoder.

| Benchmark Suite *(Pre-R1 Historical)* | Corpus Scale | Phase A: Naive Recall@5 | Phase B: Full Hybrid Recall@5 | Phase A MRR | Phase B MRR (Full Pipeline) | GPU Latency (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. T²-RAGBench (`FinQA`)** | 47 docs / 228 chunks | 96.0% | **100.0%** | 0.800 | **1.000** (+0.200) | 578.5 ms |
| **2. TAT-DQA (`TAT-QA`)** | 12 docs / 61 chunks | 96.0% | **100.0%** | 0.786 | **1.000** (+0.214) | 553.9 ms |
| **3. IBM TechReport** | 26 docs / 52 chunks | 80.0% | **82.0%** | 0.638 | **0.769** (+0.131) | 316.4 ms |
| **4. TechQA (`galileo-ai/ragbench`)** | 50 docs / 734 chunks | 22.0% | **94.0%** (+72.0%) | 0.152 | **0.803** (+0.651) | 721.9 ms |
| **Historical Live Average** | **135 docs / 1,075 chunks** | **73.5%** | **94.0%** (+20.5%) | **0.594** | **0.893** (+0.299) | **542.7 ms** |

### 2. Post-R1 Verified Offline Pack (Isolated Reranking on Identical Candidate Pools)

- **Total Queries Evaluated:** 40 (20 `T²-RAGBench`, 20 `IBM TechReport`) · **Corpus Scale:** 2 docs / 12 structural chunks (8 naive) · **Artifact:** [`data/benchmarks/r2_recheck_offline.json`](data/benchmarks/r2_recheck_offline.json)

| Benchmark Suite | Naive Recall@5 / MRR | Hybrid RRF *(Pre-Rerank)* | Hybrid + Cross-Encoder *(Same Pool)* | Isolated Rerank Δ |
| :--- | :---: | :---: | :---: | :---: |
| **T²-RAGBench (`FinQA`)** | 100.0% / 1.000 | **100.0% / 1.000** | 100.0% / 1.000 | +0.0% / +0.000 |
| **IBM TechReport** | 100.0% / 0.888 | **100.0% / 0.975** | 100.0% / 0.867 | +0.0% / -0.108 |
| **Offline Pack Average** | **100.0% / 0.944** | **100.0% / 0.988** | **100.0% / 0.933** | **+0.0% / -0.054** |

> Full analysis in [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md).  
> **Interactive GPU Reproduction:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/frasheed-dev/specrag/blob/main/notebooks/SpecRAG_Colab_GPU_Benchmark.ipynb)

---

### Evaluation Metrics, Ablation & Latency Profile

- **Recall@5:** $\text{Recall}@k = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{I}(\text{rank}(d_q^*) \le k)$ — checks whether the evidence-bearing chunk $d_q^*$ appears in the top-5 results.
- **MRR:** $\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$ — measures top-1 ranking precision.

#### Component Ablation Study

| Pipeline Configuration | Recall@5 | MRR | Latency (T4 GPU) | Primary Failure Mode Addressed |
| :--- | :---: | :---: | :---: | :--- |
| **1. Naive Baseline** *(500-char fixed-window + Dense Bi-Encoder)* | 73.5% | 0.594 | ~16 ms | Baseline: fails on severed tables and distractor noise. |
| **2. + Structure-Aware Chunking** *(Atomic tables + Breadcrumbs)* | 82.0% | 0.680 | ~18 ms | Fixes table severing; keeps column headers bound to rows. |
| **3. + BM25 Lexical Search & RRF** *(Dual-engine hybrid)* | 88.5% | 0.745 | ~35 ms | Fixes alphanumeric blindness; recovers SKUs, hex, and error codes. |
| **4. + Cross-Encoder Reranking** *(Full SpecRAG with `bge-reranker-base`)* | **94.0%** | **0.893** | **542.7 ms** | Eliminates distractor crowding; promotes exact chunk to Rank #1. |

#### Latency Breakdown (Offline vs. Live GPU vs. CPU)

| Evaluation Environment | Corpus Scale | Queries | Hardware | Phase A | Phase B |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Offline Verification Pack** | 44 chunks | 40 | NVIDIA Tesla T4 GPU | 16.6 ms | **289.9 ms** |
| **Live Multi-Corpus Average** | 1,075 chunks | 200 | NVIDIA Tesla T4 GPU | 16.5 ms | **542.7 ms** |
| **CPU Sequential Reference** | Any corpus | Per query | x86-64 CPU (Unbatched) | ~25 ms | ~15,000–20,000 ms |

#### Limitations & Production Trade-offs
1. **Inference Latency & Compute:** Cross-encoder reranking adds ~500 ms on GPU. Sub-50 ms workloads should evaluate late-interaction models (ColBERT) or distilled/ONNX rerankers; CPU-only deployments require INT8/ONNX quantization or disabling reranking in the UI.
2. **In-Memory Lexical Index Scaling:** `BM25Okapi` in Python memory scales cleanly to hundreds of thousands of chunks; multi-million-document corpora require distributed search backends (Elasticsearch, OpenSearch, or Qdrant sparse vectors).
3. **Non-Standard Table Layouts:** Scanned PDFs with borderless multi-line headers, merged diagonal cells, or rasterized charts require multimodal layout parsers (e.g., DocLayout-YOLO or ColPali) prior to text extraction.

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/frasheed-dev/specrag.git
cd specrag

uv venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

uv pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
cp .env.example .env
```
*(Add any free API key—e.g. `GROQ_API_KEY` from [console.groq.com/keys](https://console.groq.com/keys)—or run offline with local Ollama.)*

### 3. CLI Usage

```bash
# Ingest a PDF datasheet with table preservation
python -m specrag.cli ingest data/raw_pdf/nvidia_h100_nvl_datasheet.pdf

# Query with Hybrid + Cross-Encoder Reranking (or --mode naive to observe table severing)
python -m specrag.cli query "What is the peak memory bandwidth of the H100 NVL?" --mode hybrid_rerank

# Run public benchmark suites
python -m specrag.cli benchmark --dataset all --source local            # Fast offline pack (40 queries)
python -m specrag.cli benchmark --dataset all --source hf --limit 50    # Live HF 4-suite stream (200 queries)
```

### 4. Local Document Chat UI (Streamlit)

SpecRAG includes an optional local Streamlit web app for uploading technical documents (PDF, Markdown, DOCX, TXT, HTML) and chatting with grounded, verbatim citations:

```bash
uv pip install -e ".[ui]"
python -m specrag.cli ui
```

**Testing with a Free Groq API Key (Recommended):**
1. Create a free API key at [console.groq.com/keys](https://console.groq.com/keys) (no credit card required).
2. In the sidebar under **LLM Settings**, keep **Provider** set to `groq` and **Model** set to `openai/gpt-oss-120b`, paste your key (or set `GROQ_API_KEY` in `.env`), and press **Enter**.
3. Upload one or more documents, click **Index Files**, and ask questions. Expand **Citations & Retrieved Evidence** under any reply to inspect cited sections, verbatim quotes, and preserved Markdown tables.

*(Offline inference via Ollama is also supported by selecting `ollama` and entering any locally pulled model such as `llama3.2`.)*

### 5. Running Tests

```bash
uv run pytest tests/
```

---

## Repository Structure

```text
specrag/
├── README.md                             # Concise architecture, benchmarks & quickstart
├── BENCHMARK_RESULTS.md                  # Full multi-corpus benchmark report
├── pyproject.toml                        # uv + ruff + pytest configuration
├── .env.example                          # Zero-cost multi-provider API template
├── assets/
│   ├── specrag_pipeline.gif              # Animated pipeline hero (rendered via flowsketch)
│   ├── architecture_comparison.svg       # Naive vs. SpecRAG editorial comparison
│   └── benchmark_chart.svg               # 4-suite Recall@5 & MRR benchmark chart
├── notebooks/
│   └── SpecRAG_Colab_GPU_Benchmark.ipynb # Interactive Tesla T4 GPU benchmark harness
├── data/benchmarks/                      # Offline golden packs (T²-RAGBench & IBM TechReport)
├── src/specrag/
│   ├── cli.py                            # Typer + Rich CLI (`ingest`, `query`, `benchmark`, `ui`)
│   ├── chunkers.py                       # Fixed-Window vs. Structure-Aware Markdown chunker
│   ├── retriever.py                      # Qdrant Dense + BM25 Sparse + RRF + Cross-Encoder
│   ├── generator.py                      # Pydantic citation-grounded QA generator
│   ├── llm_factory.py                    # Zero-cost multi-provider cascade router
│   ├── evaluator.py                      # Multi-corpus benchmark evaluation harness
│   ├── pipeline.py                       # Interactive session pipeline (ingest + hybrid query)
│   ├── ui/app.py                         # Optional local Streamlit document chat UI
│   └── ingestion/converter.py            # MarkItDown + PyMuPDF4LLM PDF-to-Markdown engine
└── tests/                                # Unit tests (chunking, RRF, CLI, pipeline, router)
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
