import time
from dataclasses import dataclass

from .generator import OllamaClient
from .metrics import abstention_rate, mean_reciprocal_rank, recall_at_k
from .rerankers import CrossEncoderReranker, NoopReranker, _select_with_doc_cap
from .retrievers import BM25Retriever, DenseRetriever, rrf_fuse
from .schemas import EvalSample, RetrievalHit


@dataclass
class ModeConfig:
    mode: str
    dense_k: int = 30
    bm25_k: int = 30
    rrf_k: int = 60
    candidates_k: int = 20
    top_k: int = 5
    max_per_doc: int | None = 1


class BenchmarkPipeline:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        reranker: CrossEncoderReranker | NoopReranker,
        generator: OllamaClient,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.reranker = reranker
        self.generator = generator

    def retrieve(self, query: str, cfg: ModeConfig) -> list[RetrievalHit]:
        if cfg.mode == "naive":
            return self.dense.search(query, top_k=cfg.top_k)

        dense_hits = self.dense.search(query, top_k=cfg.dense_k)
        bm25_hits = self.bm25.search(query, top_k=cfg.bm25_k)
        fused = rrf_fuse(
            [dense_hits, bm25_hits],
            rrf_k=cfg.rrf_k,
            top_k=cfg.candidates_k,
            max_per_doc=2,
        )

        if cfg.mode == "hybrid":
            return _select_with_doc_cap(
                fused,
                top_k=cfg.top_k,
                max_per_doc=cfg.max_per_doc,
            )
        if cfg.mode == "hybrid_rerank":
            return self.reranker.rerank(
                query,
                fused,
                top_k=cfg.top_k,
                max_per_doc=cfg.max_per_doc,
            )

        raise ValueError(f"Unsupported mode: {cfg.mode}")

    def run_mode(self, samples: list[EvalSample], cfg: ModeConfig) -> tuple[dict, list[dict]]:
        retrieved_all: list[list[RetrievalHit]] = []
        answers: list[str] = []
        latencies_ms: list[float] = []
        records: list[dict] = []

        for s in samples:
            t0 = time.perf_counter()
            hits = self.retrieve(s.question, cfg)
            ctx = [(h.chunk.doc_id, h.chunk.title, h.chunk.text) for h in hits]
            ans = self.generator.generate(s.question, ctx)
            latencies_ms.append((time.perf_counter() - t0) * 1000)

            retrieved_all.append(hits)
            answers.append(ans)
            records.append(
                {
                    "id": s.id,
                    "question": s.question,
                    "unanswerable": s.unanswerable,
                    "expected_doc_id": s.expected_doc_id,
                    "retrieved_doc_ids": [h.chunk.doc_id for h in hits],
                    "answer": ans,
                }
            )

        expected = [s.expected_doc_id for s in samples]
        unans = [s.unanswerable for s in samples]
        summary = {
            "recall@5": round(recall_at_k(retrieved_all, expected), 4),
            "mrr": round(mean_reciprocal_rank(retrieved_all, expected), 4),
            "abstention_rate": round(abstention_rate(answers, unans), 4),
            "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 1),
        }
        return summary, records
