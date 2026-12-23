from sentence_transformers import CrossEncoder

from .schemas import RetrievalHit

_RANK_FUSION_K = 60
_CROSS_ENCODER_WEIGHT = 0.25


class NoopReranker:
    def rerank(
        self,
        query: str,
        hits: list[RetrievalHit],
        top_k: int,
        max_per_doc: int | None = None,
    ) -> list[RetrievalHit]:
        return _select_with_doc_cap(hits, top_k=top_k, max_per_doc=max_per_doc)


def _select_with_doc_cap(
    hits: list[RetrievalHit],
    top_k: int,
    max_per_doc: int | None,
) -> list[RetrievalHit]:
    if max_per_doc is None:
        return hits[:top_k]

    selected: list[RetrievalHit] = []
    doc_counts: dict[str, int] = {}
    for h in hits:
        doc_id = h.chunk.doc_id
        if doc_counts.get(doc_id, 0) >= max_per_doc:
            continue
        doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
        selected.append(h)
        if len(selected) >= top_k:
            break
    return selected


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        hits: list[RetrievalHit],
        top_k: int,
        max_per_doc: int | None = 1,
    ) -> list[RetrievalHit]:
        if not hits:
            return []
        pairs = [(query, f"{h.chunk.title}\n{h.chunk.text}") for h in hits]
        scores = self.model.predict(pairs)
        cross_order = sorted(range(len(hits)), key=lambda i: float(scores[i]), reverse=True)
        cross_ranks = {idx: rank for rank, idx in enumerate(cross_order, start=1)}
        rescored = [
            RetrievalHit(
                chunk=hit.chunk,
                score=(
                    (1 - _CROSS_ENCODER_WEIGHT) / (_RANK_FUSION_K + index + 1)
                    + _CROSS_ENCODER_WEIGHT / (_RANK_FUSION_K + cross_ranks[index])
                ),
                source="rerank",
            )
            for index, hit in enumerate(hits)
        ]
        rescored.sort(key=lambda x: x.score, reverse=True)
        return _select_with_doc_cap(rescored, top_k=top_k, max_per_doc=max_per_doc)
