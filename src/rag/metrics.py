from .schemas import RetrievalHit


def recall_at_k(retrieved_lists: list[list[RetrievalHit]], expected_doc_ids: list[str | None]) -> float:
    valid = [(r, e) for r, e in zip(retrieved_lists, expected_doc_ids) if e is not None]
    if not valid:
        return 0.0
    hits = sum(1 for r, e in valid if any(h.chunk.doc_id == e for h in r))
    return hits / len(valid)


def mean_reciprocal_rank(
    retrieved_lists: list[list[RetrievalHit]],
    expected_doc_ids: list[str | None],
) -> float:
    valid = [(r, e) for r, e in zip(retrieved_lists, expected_doc_ids) if e is not None]
    if not valid:
        return 0.0
    total = 0.0
    for hits, target in valid:
        rr = 0.0
        for rank, h in enumerate(hits, start=1):
            if h.chunk.doc_id == target:
                rr = 1.0 / rank
                break
        total += rr
    return total / len(valid)


def abstention_rate(answers: list[str], unanswerable_flags: list[bool], token: str = "NOT_FOUND") -> float:
    targets = [ans for ans, is_unans in zip(answers, unanswerable_flags) if is_unans]
    if not targets:
        return 0.0
    refused = sum(1 for ans in targets if token in ans)
    return refused / len(targets)
