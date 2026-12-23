import json
import shutil
from pathlib import Path

SRC_DIR = Path("data/raw_fastapi_docs")
DST_DIR = Path("data/corpus")
MANIFEST_PATH = Path("data/manifest.jsonl")

DST_DIR.mkdir(parents=True, exist_ok=True)

md_files = sorted(
    p for p in SRC_DIR.rglob("*.md")
    if "release-notes" not in str(p).lower()
)

with MANIFEST_PATH.open("w", encoding="utf-8") as mf:
    for idx, src in enumerate(md_files):
        rel = src.relative_to(SRC_DIR)
        doc_id = f"fastapi_{idx:03d}"
        safe_name = str(rel).replace("\\", "_").replace("/", "_")
        dst = DST_DIR / f"{doc_id}_{safe_name}"
        shutil.copy2(src, dst)

        text = src.read_text(encoding="utf-8", errors="ignore")
        title = next(
            (line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("# ")),
            src.stem,
        )

        record = {
            "doc_id": doc_id,
            "title": title,
            "source_rel_path": str(rel).replace("\\", "/"),
            "corpus_path": str(dst).replace("\\", "/"),
            "char_len": len(text),
        }
        mf.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Xong: {len(md_files)} file -> {DST_DIR} & {MANIFEST_PATH}")
