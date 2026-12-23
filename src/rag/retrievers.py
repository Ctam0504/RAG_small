import re
import numpy as np
from rank_bm25 import BM25Okapi

from .generator import OllamaClient
from .schemas import Chunk, RetrievalHit

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, client: OllamaClient) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.client = client

    def search(self, query: str, top_k: int) -> list[RetrievalHit]:
        q_vec = self.client.embed_texts([query])[0]
        scores = self.embeddings @ q_vec
        idx = np.argsort(-scores)[:top_k]
        return [
            RetrievalHit(chunk=self.chunks[int(i)], score=float(scores[int(i)]), source="dense")
            for i in idx
        ]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, top_k: int) -> list[RetrievalHit]:
        scores = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-scores)[:top_k]
        return [
            RetrievalHit(chunk=self.chunks[int(i)], score=float(scores[int(i)]), source="bm25")
            for i in idx
        ]


def rrf_fuse(
    ranked_lists: list[list[RetrievalHit]],
    rrf_k: int = 60,
    top_k: int = 20,
    max_per_doc: int | None = None,
) -> list[RetrievalHit]:
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}

    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk.chunk_id
            by_id[cid] = hit.chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    result: list[RetrievalHit] = []
    doc_counts: dict[str, int] = {}

    for cid, score in ordered:
        chunk = by_id[cid]
        if max_per_doc is not None and doc_counts.get(chunk.doc_id, 0) >= max_per_doc:
            continue
        doc_counts[chunk.doc_id] = doc_counts.get(chunk.doc_id, 0) + 1
        result.append(RetrievalHit(chunk=chunk, score=score, source="rrf"))
        if len(result) >= top_k:
            break

    return result
