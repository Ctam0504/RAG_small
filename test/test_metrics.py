from src.rag.metrics import abstention_rate, mean_reciprocal_rank, recall_at_k
from src.rag.rerankers import CrossEncoderReranker
from src.rag.retrievers import rrf_fuse
from src.rag.schemas import Chunk, RetrievalHit


def _hit(doc_id: str, score: float = 1.0) -> RetrievalHit:
    return RetrievalHit(
        chunk=Chunk(chunk_id=f"{doc_id}_c0", doc_id=doc_id, title=doc_id, text="body"),
        score=score,
        source="test",
    )


def test_recall_and_mrr():
    retrieved = [[_hit("d2"), _hit("d1")], [_hit("d9")]]
    expected = ["d1", "d3"]
    assert recall_at_k(retrieved, expected) == 0.5
    assert mean_reciprocal_rank(retrieved, expected) == 0.25


def test_abstention_rate():
    answers = ["NOT_FOUND", "Some answer", "NOT_FOUND"]
    flags = [True, False, True]
    assert abstention_rate(answers, flags) == 1.0


def test_rrf_fuse_prioritizes_consensus():
    list_a = [_hit("d1"), _hit("d2")]
    list_b = [_hit("d2"), _hit("d3")]
    fused = rrf_fuse([list_a, list_b], rrf_k=60, top_k=2)
    assert [h.chunk.doc_id for h in fused] == ["d2", "d1"]


def test_cross_encoder_rerank_blends_with_initial_rank(monkeypatch):
    class FakeCrossEncoder:
        def __init__(self, _model_name: str):
            pass

        def predict(self, _pairs: list[tuple[str, str]]) -> list[float]:
            scores = [float(index) for index in range(20)]
            scores[3] = 100.0
            return scores

    monkeypatch.setattr("src.rag.rerankers.CrossEncoder", FakeCrossEncoder)
    reranker = CrossEncoderReranker("fake-model")
    hits = [_hit(f"d{index}") for index in range(20)]

    reranked = reranker.rerank("query", hits, top_k=5, max_per_doc=1)

    assert reranked[0].chunk.doc_id == "d3"
