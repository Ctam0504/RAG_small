import io
import zipfile
from pathlib import Path
import urllib.request

ZIP_URL = "https://github.com/fastapi/fastapi/archive/refs/heads/master.zip"
OUT_DIR = Path("data/raw_fastapi_docs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with urllib.request.urlopen(ZIP_URL, timeout=120) as resp:
    data = resp.read()

count = 0
with zipfile.ZipFile(io.BytesIO(data)) as zf:
    for member in zf.namelist():
        if "/docs/en/docs/" in member and member.endswith(".md"):
            rel_name = member.split("/docs/en/docs/", 1)[1]
            target = OUT_DIR / rel_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(member))
            count += 1

print(f"Đã giải nén {count} file .md vào {OUT_DIR}")
