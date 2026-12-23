from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class RetrievalHit:
    chunk: Chunk
    score: float
    source: str


@dataclass(frozen=True)
class EvalSample:
    id: str
    question: str
    expected_doc_id: str | None
    unanswerable: bool = False
