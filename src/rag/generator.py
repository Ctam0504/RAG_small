import time
import numpy as np
import requests


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        embed_model: str,
        gen_model: str,
        num_ctx: int = 4096,
        timeout_sec: int = 180,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.gen_model = gen_model
        self.num_ctx = num_ctx
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _post_with_retry(self, path: str, payload: dict) -> dict:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}{path}",
                    json=payload,
                    timeout=self.timeout_sec,
                )
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Ollama request failed on {path}") from last_err

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for text in texts:
            data = self._post_with_retry(
                "/api/embeddings",
                {"model": self.embed_model, "prompt": text},
            )
            vec = np.asarray(data["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)

    def generate(self, query: str, contexts: list[tuple[str, str, str]]) -> str:
        ctx_block = "\n\n".join(
            f"[{doc_id} | {title}]\n{text[:600]}" for doc_id, title, text in contexts
        )
        prompt = (
            "Answer ONLY using the provided context. "
            "If the context does not contain the answer, reply strictly with: NOT_FOUND.\n\n"
            f"Context:\n{ctx_block}\n\nQuestion: {query}\nAnswer:"
        )
        data = self._post_with_retry(
            "/api/generate",
            {
                "model": self.gen_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_ctx": self.num_ctx},
            },
        )
        return data.get("response", "").strip()
