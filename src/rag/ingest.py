import json
from pathlib import Path

from .schemas import Chunk


def load_chunks(manifest_path: Path, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    step = chunk_size - overlap
    chunks: list[Chunk] = []

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)
        text = Path(meta["corpus_path"]).read_text(encoding="utf-8", errors="ignore")

        start = 0
        cid = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    Chunk(
                        chunk_id=f"{meta['doc_id']}_c{cid}",
                        doc_id=meta["doc_id"],
                        title=meta["title"],
                        text=piece,
                    )
                )
                cid += 1
            start += step

    return chunks
