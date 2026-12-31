# SpecRAG: Public Multi-Benchmark Performance Results

> **Scorer Integrity Update (M2.1 · `R1` & `R2`):**  
> As of `R1`, `src/specrag/evaluator.py` enforces **strict exact `doc_id` matching** and **strict supporting evidence matching** (`ground_truth_answer` or `expected_section_or_clause` containment — unrelated tables in the same document and similarly named documents are rejected).  
> As of `R2`, `BenchmarkRunner.run_benchmark()` evaluates **Stage 1 Hybrid RRF** and **Stage 2 Cross-Encoder Reranking** on the **exact same 20-candidate pool** per query and saves per-query ranks, exact configuration, and latencies to [`data/benchmarks/r2_recheck_offline.json`](data/benchmarks/r2_recheck_offline.json).

---

## 1. Post-R1 Verified Recheck — Curated Offline Pack (40 Queries, Local CPU)

- **Artifact:** [`data/benchmarks/r2_recheck_offline.json`](data/benchmarks/r2_recheck_offline.json)
- **Configuration:** `BAAI/bge-small-en-v1.5` (384-dim dense), `BAAI/bge-reranker-base` (cross-encoder), Naive 500-char / 50-char overlap, Structure-Aware `max_prose_chunk_size=1200`, RRF $k_0 = 60$, `candidate_pool_size=20`, `top_k=5`.
- **Corpus Scale:** 2 documents · 12 structural chunks (6 per doc) / 8 naive chunks (4 per doc) · 40 golden queries (20 `T²-RAGBench`, 20 `IBM TechReport`).

| Benchmark Suite | Phase A: Naive (500-char Dense) | Phase B1: Hybrid RRF *(Pre-Rerank, Pool=20)* | Phase B2: Hybrid + Cross-Encoder *(Identical Pool)* | Isolated Rerank Delta *(B2 − B1)* | Avg Latency *(CPU: Naive / RRF / Rerank)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **T²-RAGBench (`FinQA`, 20q)** | 100.0% / 1.000 | **100.0% / 1.000** | 100.0% / 1.000 | +0.0% / +0.000 | 43.2 / 53.7 / 16,809.6 ms |
| **IBM TechReport (20q)** | 100.0% / 0.888 | **100.0% / 0.975** | 100.0% / 0.867 | +0.0% / **-0.108** | 46.8 / 45.2 / 14,343.9 ms |
| **Offline Average (40q)** | **100.0% / 0.944** | **100.0% / 0.988** | **100.0% / 0.933** | **+0.0% / -0.054** | **45.0 / 49.5 / 15,576.8 ms** |

### Key R2 Finding: Isolated Cross-Encoder Effect on Small Corpora
- On the small 6-chunk offline corpora, **Stage 1 Structure-Aware + BM25 Hybrid RRF** achieves **100.0% Recall@5 and 0.988 MRR in 49.5 ms** on CPU (lifting IBM MRR from `0.888` to `0.975`).
- Applying Cross-Encoder reranking on the **identical candidate pool** yields **+0.0% Recall@5 and -0.054 MRR** (`-0.108` on IBM) while adding ~15.5 s CPU latency. On small, low-distractor corpora with exact hardware identifiers (`PowerAXON`, `SMT8`, `32 Gbps NRZ`), BM25 + RRF already ranks the exact table at #1; Cross-Encoder reranking is best reserved for high-distractor corpora on GPU.

---

## 2. Historical Live Hugging Face Hub Stream (Pre-R1 Scorer · Colab Tesla T4 GPU)

> **Important Label & Reconciliation Notice (`R2`):**  
> The table below reflects **historical pre-R1 full-pipeline retrieval results** (200 live queries across 1,075 chunks on Google Colab Tesla T4 GPU).  
> Specifically, **`22.0% → 94.0%` on TechQA is a historical full-pipeline retrieval result** (Structure-Aware Chunking + BM25 + Qdrant Dense + RRF + Cross-Encoder) — **never** Cross-Encoder reranking alone and **never** end-to-end answer accuracy. A post-R1 Colab T4 GPU rerun is required to confirm post-R1 live-stream deltas and isolated live-stream reranking deltas.

| Benchmark Suite *(Pre-R1 Historical)* | Corpus Scale (Live Streamed) | Phase A: Naive Recall@5 | Phase B: Full Hybrid Recall@5 | Phase A MRR | Phase B MRR (Full Pipeline) | GPU Latency (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. T²-RAGBench (`FinQA`)** | 47 docs / 228 chunks | 96.0% | **100.0%** | 0.800 | **1.000** (+0.200) | 578.5 ms |
| **2. TAT-DQA (`TAT-QA`)** | 12 docs / 61 chunks | 96.0% | **100.0%** | 0.786 | **1.000** (+0.214) | 553.9 ms |
| **3. IBM TechReport** | 26 docs / 52 chunks | 80.0% | **82.0%** | 0.638 | **0.769** (+0.131) | 316.4 ms |
| **4. TechQA (`galileo-ai/ragbench`)** | 50 docs / 734 chunks | 22.0% | **94.0%** (+72.0%) | 0.152 | **0.803** (+0.651) | 721.9 ms |
| **Historical Live Average** | **135 docs / 1,075 chunks** | **73.5%** | **94.0%** (+20.5%) | **0.594** | **0.893** (+0.299) | **542.7 ms** |

---

## 3. Reconciliation Deltas (Pre-R1 vs. Post-R1)

Flagged for downstream reconciliation across `genai-pro-web` (`WEB-03`), `EP02`, and `profile/portfolio.md`:

| Metric / Claim | Pre-R1 Reported Value | Post-R1 Verified Value | Action Required |
| :--- | :---: | :---: | :--- |
| **Offline Pack Scale** | 2 docs / 44 chunks | 2 docs / **12 structural chunks** (8 naive) | Update chunk count in docs/posts. |
| **Offline Naive MRR** | 0.802 (T2: 0.875, IBM: 0.729) | **0.944** (T2: 1.000, IBM: 0.888) | Update baseline MRR. |
| **Offline Hybrid RRF MRR (No Rerank)** | *Not isolated* | **0.988** (T2: 1.000, IBM: 0.975) | Highlight Stage 1 RRF strength on small corpora. |
| **Offline Hybrid + Rerank MRR** | 0.936 (T2: 1.000, IBM: 0.871) | **0.933** (T2: 1.000, IBM: 0.867; rerank Δ `-0.054`) | Do not claim Cross-Encoder improves small-corpus MRR. |
| **TechQA `22.0% → 94.0%`** | Full-pipeline retrieval (Colab T4) | **Historical pre-R1 full-pipeline retrieval** (pending Colab T4 rerun) | Never cite as reranking alone or answer accuracy. |

---

## 4. System Limitations & Production Trade-offs

1. **Cross-Encoder Utility Depends on Distractor Density & Hardware:** On small corpora (≤50 chunks), Stage 1 Hybrid RRF (`~50 ms` on CPU) matches or exceeds Cross-Encoder MRR without the ~500 ms GPU / ~15 s CPU reranking overhead. Cross-Encoder reranking is justified primarily on high-distractor corpora with GPU or quantized ONNX inference.
2. **In-Memory BM25 Scaling:** `BM25Okapi` in Python memory scales cleanly up to hundreds of thousands of chunks; multi-million-document corpora require distributed search backends (Elasticsearch, OpenSearch, or Qdrant sparse vectors).
3. **Complex Table Geometries:** Borderless multi-line headers, diagonally split cells, or rasterized chart tables require multimodal layout parsers (e.g., DocLayout-YOLO or ColPali) prior to text extraction.

---

## 5. Reproducibility

- **Local Offline Recheck (Post-R1):** `python -m specrag.cli benchmark --dataset all --source local`
- **Google Colab T4 GPU (Live 4-Suite Stream):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/frasheed-dev/specrag/blob/main/notebooks/SpecRAG_Colab_GPU_Benchmark.ipynb)
