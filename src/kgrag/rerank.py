"""Cross-encoder reranking. Loads lazily and degrades to identity on failure so the
pipeline never dies because a model file could not be fetched."""

from __future__ import annotations

import warnings


class Reranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        self.model = None
        self.model_name = model_name
        try:
            try:
                from fastembed import TextCrossEncoder  # fastembed >= 0.6 layout
            except ImportError:
                from fastembed.rerank.cross_encoder import TextCrossEncoder  # 0.4/0.5

            self.model = TextCrossEncoder(model_name=model_name)
        except Exception as exc:  # pragma: no cover - environment dependent
            warnings.warn(f"reranker unavailable ({exc}); falling back to no-op")

    def rerank(self, query: str, doc_ids: list[str], doc_texts: list[str]) -> list[tuple[str, float]]:
        if self.model is None or not doc_ids:
            return list(zip(doc_ids, [0.0] * len(doc_ids)))
        pairs = [(query, t) for t in doc_texts]
        try:
            scores = list(self.model.rerank(query, doc_texts))
        except TypeError:
            scores = [float(s) for s in self.model.rerank(pairs)]
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"rerank failed ({exc}); falling back to no-op")
            return list(zip(doc_ids, [0.0] * len(doc_ids)))
        order = sorted(range(len(doc_ids)), key=lambda i: scores[i], reverse=True)
        return [(doc_ids[i], float(scores[i])) for i in order]
