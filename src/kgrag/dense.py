"""Dense retrieval with fastembed (ONNX, CPU) so no torch install is required."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np


class DenseIndex:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name)

    def encode_docs(self, texts: list[str], batch_size: int = 64,
                    progress_every: int = 1024) -> np.ndarray:
        total = len(texts)
        started = time.monotonic()
        vecs: list[np.ndarray] = []
        for completed, vector in enumerate(
            self.model.embed(texts, batch_size=batch_size), start=1
        ):
            vecs.append(np.asarray(vector, dtype=np.float32))
            if progress_every and (completed % progress_every == 0 or completed == total):
                elapsed = time.monotonic() - started
                rate = completed / max(elapsed, 1e-9)
                print(
                    f"dense progress: {completed}/{total} "
                    f"({completed / max(total, 1):.1%}) "
                    f"{rate:.1f} docs/s, {elapsed:.1f}s elapsed",
                    flush=True,
                )
        mat = np.vstack(vecs)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-9)

    def encode_query(self, query: str) -> np.ndarray:
        try:
            vec = next(iter(self.model.query_embed([query])))
        except Exception:
            vec = next(iter(self.model.embed([query])))
        v = np.asarray(vec, dtype=np.float32)
        return v / max(1e-9, float(np.linalg.norm(v)))

    @staticmethod
    def save(path: str | Path, ids: list[str], mat: np.ndarray) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, ids=np.array(ids), mat=mat)

    @staticmethod
    def load(path: str | Path) -> tuple[list[str], np.ndarray]:
        z = np.load(Path(path))
        return [str(x) for x in z["ids"]], z["mat"]
