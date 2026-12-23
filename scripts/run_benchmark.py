import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.rag.generator import OllamaClient
from src.rag.ingest import load_chunks
from src.rag.pipeline import BenchmarkPipeline, ModeConfig
from src.rag.rerankers import CrossEncoderReranker, NoopReranker
from src.rag.retrievers import BM25Retriever, DenseRetriever
from src.rag.schemas import EvalSample


def load_samples(path: Path) -> list[EvalSample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalSample(
            id=item["id"],
            question=item["question"],
            expected_doc_id=item.get("expected_doc_id"),
            unanswerable=bool(item.get("unanswerable", False)),
        )
        for item in raw
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark.yaml")
    parser.add_argument("--modes", nargs="+", default=["naive", "hybrid", "hybrid_rerank"])
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    artifacts = Path(paths["artifacts_dir"])
    artifacts.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks(
        Path(paths["manifest"]),
        chunk_size=cfg["chunking"]["chunk_size"],
        overlap=cfg["chunking"]["overlap"],
    )

    oll_cfg = cfg["ollama"]
    client = OllamaClient(
        base_url=oll_cfg["base_url"],
        embed_model=oll_cfg["embed_model"],
        gen_model=oll_cfg["gen_model"],
        num_ctx=oll_cfg["num_ctx"],
        timeout_sec=oll_cfg["timeout_sec"],
        max_retries=oll_cfg["max_retries"],
    )

    emb_path = Path(paths["embeddings_cache"])
    if emb_path.exists():
        embeddings = np.load(emb_path)
    else:
        embeddings = client.embed_texts([c.text for c in chunks])
        np.save(emb_path, embeddings)

    dense = DenseRetriever(chunks, embeddings, client)
    bm25 = BM25Retriever(chunks)
    reranker = CrossEncoderReranker(cfg["reranker"]["model_name"])
    pipeline = BenchmarkPipeline(dense, bm25, reranker, client)

    samples = load_samples(Path(paths["eval_set"]))
    ret_cfg = cfg["retrieval"]
    report: dict[str, dict] = {}

    for mode in args.modes:
        active_reranker = reranker if mode == "hybrid_rerank" else NoopReranker()
        pipeline.reranker = active_reranker
        mode_cfg = ModeConfig(
            mode=mode,
            dense_k=ret_cfg["dense_k"],
            bm25_k=ret_cfg["bm25_k"],
            rrf_k=ret_cfg["rrf_k"],
            candidates_k=cfg["reranker"]["candidates_k"],
            top_k=ret_cfg["top_k"],
            max_per_doc=ret_cfg.get("max_per_doc", 1),
        )
        summary, records = pipeline.run_mode(samples, mode_cfg)
        report[mode] = summary
        (artifacts / f"answers_{mode}.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (artifacts / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
