# SpecRAG: Public Multi-Benchmark Performance Results

> **Scorer Integrity Update (M2.1 · `R1` & `R2`):**  
> As of `R1` (`74e57f2`), `src/specrag/evaluator.py` enforces **strict exact `doc_id` matching** and **strict supporting evidence matching** (`ground_truth_answer` or `expected_section_or_clause` containment — unrelated tables in the same document and similarly named documents are rejected).  
> As of `R2`, `BenchmarkRunner.run_benchmark()` evaluates **Stage 1 Hybrid RRF** and **Stage 2 Cross-Encoder Reranking** on the **exact same 20-candidate pool** per query and persists per-query ranks, exact configuration, and latencies:
> - **Live 200q HF Stream (Tesla T4 GPU):** [`data/benchmarks/r2_recheck_hf_live_t4.json`](data/benchmarks/r2_recheck_hf_live_t4.json)
> - **Offline 40q Pack (Local CPU):** [`data/benchmarks/r2_recheck_offline.json`](data/benchmarks/r2_recheck_offline.json)

---

## 1. Post-R1 Verified Live Hugging Face Hub Stream (200 Queries · NVIDIA Tesla T4 GPU)

- **Artifact:** [`data/benchmarks/r2_recheck_hf_live_t4.json`](data/benchmarks/r2_recheck_hf_live_t4.json)
- **Configuration:** `BAAI/bge-small-en-v1.5` (384-dim dense), `BAAI/bge-reranker-base` (cross-encoder), Naive 500-char / 50-char overlap, Structure-Aware `max_prose_chunk_size=1200`, RRF $k_0 = 60$, `candidate_pool_size=20`, `top_k=5`.
- **Corpus Scale:** 135 documents · 1,075 structural chunks (2,768 naive chunks) · 200 queries (50 per suite).

| Benchmark Suite *(Post-R1 · T4 GPU)* | Scale *(docs / struct / naive)* | Phase A: Naive *(500-char Dense)* | Phase B1: Hybrid RRF *(Pre-Rerank, Pool=20)* | Phase B2: Hybrid + Cross-Encoder *(Same Pool)* | Isolated Rerank Δ *(B2 − B1)* | Latency *(T4: Naive / RRF / Rerank)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. T²-RAGBench (`FinQA`, 50q)** | 47 / 228 / 482 | 90.0% / 0.749 | 100.0% / 0.977 | **100.0% / 1.000** | +0.0% / **+0.023** | 15.9 / 17.5 / 858.9 ms |
| **2. TAT-DQA (`TAT-QA`, 50q)** | 12 / 61 / 98 | 86.0% / 0.660 | 100.0% / 0.990 | **100.0% / 1.000** | +0.0% / **+0.010** | 15.4 / 15.7 / 563.9 ms |
| **3. IBM TechReport (50q)** | 26 / 52 / 52 | 80.0% / 0.638 | **90.0% / 0.798** | 82.0% / 0.769 | **-8.0%** / **-0.029** | 19.6 / 20.2 / 323.9 ms |
| **4. TechQA (`galileo-ai/ragbench`, 50q)** | 50 / 734 / 2,136 | 22.0% / 0.152 | **98.0% / 0.880** | 94.0% / 0.803 | **-4.0%** / **-0.077** | 19.3 / 45.8 / 774.0 ms |
| **Live 4-Suite Average (200q)** | **135 / 1,075 / 2,768** | **69.5% / 0.550** | **97.0% / 0.911** | **94.0% / 0.893** | **-3.0% / -0.018** | **17.5 / 24.8 / 630.2 ms** |

### Key R2 Findings (Isolated Cross-Encoder Reranking on Identical Candidate Pools)
1. **Structure-Aware Chunking + BM25 + Dense RRF drives the retrieval gain:** Moving from Phase A (Naive) to Phase B1 (Structure-Aware + BM25 + Dense RRF, **no reranker**) lifts 4-suite average Recall@5 from **69.5% → 97.0% (+27.5%)** and MRR from **0.550 → 0.911 (+0.361)** in just **24.8 ms** on T4 GPU.
2. **Cross-Encoder reranking is domain-dependent, not universally additive:**
   - **Financial tabular suites (`FinQA`, `TAT-DQA`):** `bge-reranker-base` adds a clean Top-1 precision lift (`0.977 → 1.000` and `0.990 → 1.000`), ranking the exact table #1 on 100% of queries.
   - **Technical identifier / troubleshooting suites (`IBM`, `TechQA`):** Adding `bge-reranker-base` on top of the exact same 20-candidate pool **reduces** Recall@5 (`-8.0%` on IBM, `-4.0%` on TechQA) and MRR (`-0.029` on IBM, `-0.077` on TechQA) while adding ~300–730 ms latency. When queries hinge on exact error codes or hardware tokens, BM25 lexical anchoring in Stage 1 RRF outperforms general-purpose cross-encoder rescoring.
3. **Strict Labeling of `22.0% → 94.0%`:** On TechQA, **`22.0% → 94.0%`** (and **`22.0% → 98.0%`** for Stage 1 RRF) is strictly a **full-pipeline retrieval Recall@5 result** (Structure-Aware Chunking + Technical BM25 + Dense Qdrant RRF [+ Cross-Encoder]) — **never** Cross-Encoder reranking alone and **never** end-to-end LLM answer accuracy.

---

## 2. Post-R1 Verified Curated Offline Pack (40 Queries · Local CPU)

- **Artifact:** [`data/benchmarks/r2_recheck_offline.json`](data/benchmarks/r2_recheck_offline.json)
- **Corpus Scale:** 2 documents · 12 structural chunks (6 per doc) / 8 naive chunks (4 per doc) · 40 golden queries.

| Benchmark Suite *(Post-R1 · Local CPU)* | Phase A: Naive *(500-char Dense)* | Phase B1: Hybrid RRF *(Pre-Rerank, Pool=20)* | Phase B2: Hybrid + Cross-Encoder *(Same Pool)* | Isolated Rerank Δ *(B2 − B1)* | Avg Latency *(CPU: Naive / RRF / Rerank)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **T²-RAGBench (`FinQA`, 20q)** | 100.0% / 1.000 | **100.0% / 1.000** | 100.0% / 1.000 | +0.0% / +0.000 | 43.2 / 53.7 / 16,809.6 ms |
| **IBM TechReport (20q)** | 100.0% / 0.888 | **100.0% / 0.975** | 100.0% / 0.867 | +0.0% / **-0.108** | 46.8 / 45.2 / 14,343.9 ms |
| **Offline Average (40q)** | **100.0% / 0.944** | **100.0% / 0.988** | **100.0% / 0.933** | **+0.0% / -0.054** | **45.0 / 49.5 / 15,576.8 ms** |

---

## 3. Reconciliation Deltas (Pre-R1 vs. Post-R1)

Flagged for downstream reconciliation across `genai-pro-web` (`WEB-03`), `EP02`, and `profile/portfolio.md`:

| Metric / Claim | Pre-R1 Reported Value | Post-R1 Verified Value | Reconciliation Note |
| :--- | :---: | :---: | :--- |
| **Live 4-Suite Naive Average** | 73.5% / 0.594 | **69.5% / 0.550** (`FinQA` 90%/0.749, `TAT-DQA` 86%/0.660) | R1 removed false hits from unrelated tables in Naive baseline. |
| **Live 4-Suite Hybrid RRF (Pre-Rerank)** | *Not isolated* | **97.0% / 0.911** (`24.8 ms` T4) | Beats Cross-Encoder on 4-suite average (`+3.0%` Recall, `+0.018` MRR, 25× faster). |
| **Live 4-Suite Hybrid + Cross-Encoder** | 94.0% / 0.893 (`542.7 ms`) | **94.0% / 0.893** (`630.2 ms` T4) | **Zero false hits** in SpecRAG live scores; identical post-R1. |
| **TechQA `22.0% → 94.0%`** | Full-pipeline retrieval | **22.0% → 98.0% (RRF)** / **94.0% (+Rerank)** | Strictly full-pipeline retrieval Recall@5 — never reranking alone or answer accuracy. |
| **Offline Pack Scale & MRR** | 44 chunks · Naive 0.802 / Hybrid 0.936 | **12 struct chunks** · Naive 0.944 / **RRF 0.988** / Rerank 0.933 | Update chunk count and highlight Stage 1 RRF. |

---

## 4. System Limitations & Production Trade-offs

1. **Cross-Encoder Trade-off:** `bge-reranker-base` adds +600 ms on T4 GPU (~15 s on CPU) and improves financial table Top-1 precision (`0.977 → 1.000`), but slightly degrades Recall@5 on exact-ID technical corpora (`IBM`, `TechQA`) compared to Stage 1 Hybrid RRF (`24.8 ms`). Treat reranking as an **optional, domain-tuned stage** rather than a mandatory default.
2. **In-Memory BM25 Scaling:** `BM25Okapi` in Python memory scales cleanly up to hundreds of thousands of chunks; multi-million-document corpora require distributed search backends (Elasticsearch, OpenSearch, or Qdrant sparse vectors).
3. **Complex Table Geometries:** Borderless multi-line headers, diagonally split cells, or rasterized chart tables require multimodal layout parsers (e.g., DocLayout-YOLO or ColPali) prior to text extraction.

---

## 5. Reproducibility

- **Local Offline Recheck (Post-R1):** `python -m specrag.cli benchmark --dataset all --source local`
- **Google Colab T4 GPU (Live 4-Suite Stream):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/frasheed-dev/specrag/blob/main/notebooks/SpecRAG_Colab_GPU_Benchmark.ipynb)
