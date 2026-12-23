from sentence_transformers import CrossEncoder

from .schemas import RetrievalHit


class NoopReranker:
    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        return hits[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        if not hits:
            return []
        pairs = [(query, h.chunk.text) for h in hits]
        scores = self.model.predict(pairs)
        rescored = [
            RetrievalHit(chunk=h.chunk, score=float(s), source="rerank")
            for h, s in zip(hits, scores)
        ]
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_k]
