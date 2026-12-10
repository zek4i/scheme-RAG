"""Optional cross-encoder reranker (needs ``sentence-transformers``)."""
from __future__ import annotations

from typing import Sequence

from .errors import MissingDependencyError


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise MissingDependencyError(
                "Reranking needs sentence-transformers: pip install -r requirements-ml.txt"
            ) from exc
        self._model = CrossEncoder(model_name)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]
