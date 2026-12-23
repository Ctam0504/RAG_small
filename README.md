# RAG-small: FastAPI Documentation Retrieval Benchmark

This project experiments with a Retrieval-Augmented Generation (RAG) pipeline over FastAPI documentation. The benchmark compares dense retrieval, hybrid retrieval (dense + BM25), and hybrid retrieval with reranking. After retrieval, Ollama generates an answer using the retrieved chunks.

## Pipeline

```text
Question
   ├── Naive: Dense retrieval ───────────────────────────┐
   └── Hybrid: Dense + BM25 → Reciprocal Rank Fusion ────┤
                          → (optional) CrossEncoder ─────┤
                                                         ↓
                                          Top 5 chunks → Ollama
```

### Current Components

| Component | Configuration / behavior |
|---|---|
| Chunking | Reads documents listed in the manifest; chunk size is 800 characters with a 120-character overlap. |
| Dense retriever | Generates embeddings with `nomic-embed-text` via Ollama; ranks them using the dot product of normalized vectors. |
| Sparse retriever | BM25 (`rank_bm25`), tokenized using ASCII letters, digits, and underscores. |
| Fusion | Reciprocal Rank Fusion (RRF), `rrf_k=60`; retrieves up to 30 results from each retriever and merges up to 20 candidates. |
| Per-document limit | Up to 2 chunks per document in the RRF candidate list; at most 1 chunk per document in the final results. |
| Reranker | `BAAI/bge-reranker-base`, scoring the question against `title + chunk text`. The current version combines the RRF rank (75%) and CrossEncoder rank (25%) using weighted Reciprocal Rank Fusion. |
| Generator | Ollama model `qwen2.5-coder:7b`, generating an answer from up to 5 retrieved chunks. |

## Benchmark Modes

| Mode | Retrieval components | Final ranking |
|---|---|---|
| `naive` | Dense retrieval (`nomic-embed-text`) | Top 5 dense results |
| `hybrid` | Dense + BM25 | RRF, top 5, max 1 chunk per document |
| `hybrid_rerank` | Dense + BM25 → RRF with 20 candidates | Combines RRF and CrossEncoder ranks, top 5, max 1 chunk per document |

`hybrid_rerank` does not use raw CrossEncoder scores alone. The current version preserves the initial ranking signal to reduce the chance of relevant documents being pushed down when the reranker disagrees with the benchmark's target ranking.

## Benchmark Results

The results below are from two runs provided during development. Run 1 was before combining the RRF and CrossEncoder ranks; Run 2 was after that change.

| Mode | Recall@5 (Run 1) | MRR (Run 1) | Latency (Run 1) | Recall@5 (Run 2) | MRR (Run 2) | Latency (Run 2) |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 1.0000 | 0.8889 | 22.37 s | 0.9545 | 0.8333 | 23.02 s |
| `hybrid` | 1.0000 | 0.8889 | 21.91 s | 1.0000 | 0.8750 | 20.96 s |
| `hybrid_rerank` | 0.8889 | 0.6667 | 22.38 s | 1.0000 | 0.8409 | 22.24 s |

| Mode | Abstention rate (Run 1) | Abstention rate (Run 2) |
|---|---:|---:|
| `naive` | 1.0000 | 1.0000 |
| `hybrid` | 1.0000 | 1.0000 |
| `hybrid_rerank` | 1.0000 | 1.0000 |

### Interpreting the Metrics

- **Recall@5**: the proportion of answerable questions for which the `expected_doc_id` appears in the top 5 results. Questions without an expected document (`expected_doc_id: null`) are excluded.
- **MRR (Mean Reciprocal Rank)**: the mean reciprocal rank of the expected document. A document at rank 1 contributes `1`, at rank 2 contributes `1/2`, and so on. Recall can remain unchanged while MRR decreases if the correct document is found lower in the ranking.
- **Abstention rate**: the proportion of questions marked unanswerable whose answers contain `NOT_FOUND`. This is not a measure of answer accuracy for answerable questions.
- **Latency**: average time per question, including retrieval and answer generation. It varies with the machine, cache state, and Ollama response time.

In Run 2, hybrid has the highest MRR (`0.8750`). The reranker change improved `hybrid_rerank` from `0.6667` to `0.8409` MRR and from `0.8889` to `1.0000` Recall@5 across the reported runs, but it still did not outperform hybrid on MRR.

**Comparison caveat:** these are benchmark runs, not a fully controlled ablation. The `naive` and `hybrid` scores also changed between runs, so the differences cannot be attributed solely to the reranker change. For a reliable comparison, keep the manifest, evaluation set, configuration, models, and cache fixed, then run each variant on the same data and compare results per question. These metrics evaluate retrieval and abstention on unanswerable questions; they do not fully assess the correctness or semantic quality of generated answers.

## Running the Benchmark

### Requirements

- Python and the Python libraries used by the project.
- Ollama running at the URL configured in `config/benchmark.yaml`.
- The Ollama models `nomic-embed-text` and `qwen2.5-coder:7b` pulled locally.
- `BAAI/bge-reranker-base`, downloaded from Hugging Face when the reranking mode is run for the first time.

From the repository root:

```powershell
python -m scripts.run_benchmark
```

Run one or more modes:

```powershell
python -m scripts.run_benchmark --modes hybrid_rerank
python -m scripts.run_benchmark --modes naive hybrid
```

Configure the manifest, evaluation set, chunking, models, candidate count, and `top_k` in [`config/benchmark.yaml`](config/benchmark.yaml). The evaluation questions are in [`data/eval.json`](data/eval.json).

### Outputs

The benchmark writes results to `artifacts/`:

- `report.json`: aggregate metrics for the modes that were run.
- `answers_<mode>.json`: answers, retrieved documents, and per-question details.
- `embeddings.npy`: cached corpus embeddings, created if the file does not already exist.
