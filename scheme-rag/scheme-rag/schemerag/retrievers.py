"""Retrievers: BM25 (words), TF-IDF over character n-grams, optional dense embeddings, and RRF fusion.

Every retriever exposes ``search(query, n) -> list[(chunk_index, score)]`` sorted best-first.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Protocol, Sequence

from .config import CACHE_DIR, PipelineConfig
from .data import Chunk
from .errors import MissingDependencyError
from .textnorm import content_tokens


class Retriever(Protocol):
    name: str
    lexical: bool  # True -> receives the (optionally expanded) query; False -> raw query

    def search(self, query: str, n: int) -> list[tuple[int, float]]: ...


def _top(scores: dict[int, float], n: int) -> list[tuple[int, float]]:
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class BM25Retriever:
    """Okapi BM25 over normalised word tokens."""

    name = "bm25"
    lexical = True

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_len: list[int] = []
        for i, chunk in enumerate(chunks):
            tokens = content_tokens(chunk.index_text)
            self._doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self._postings[term].append((i, tf))
        self._n = len(chunks)
        self._avgdl = sum(self._doc_len) / self._n if self._n else 0.0

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(content_tokens(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (self._n - df + 0.5) / (df + 0.5))
            for i, tf in postings:
                norm = 1 - self.b + self.b * self._doc_len[i] / self._avgdl
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return _top(scores, n)


class CharNgramRetriever:
    """TF-IDF cosine over character n-grams inside word boundaries.

    Why: Telugu/Hindi are morphologically rich (suffixes glue onto words: యోజనకు vs యోజన) and
    romanised text has no standard spelling (kisan / kisaan / kissan). Character n-grams
    absorb both without any language-specific stemmer.
    """

    name = "char"
    lexical = True

    def __init__(self, chunks: Sequence[Chunk], ngram_sizes: tuple[int, ...] = (3, 4)):
        self.sizes = ngram_sizes
        docs = [Counter(self._ngrams(c.index_text)) for c in chunks]
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(doc.keys())
        self._idf = {g: math.log((n_docs + 1) / (d + 1)) + 1.0 for g, d in df.items()}
        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            vec = {g: (1 + math.log(tf)) * self._idf[g] for g, tf in doc.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            for g, v in vec.items():
                self._postings[g].append((i, v / norm))

    def _ngrams(self, text: str) -> list[str]:
        grams: list[str] = []
        for token in content_tokens(text):
            padded = f"^{token}$"
            for size in self.sizes:
                grams.extend(padded[i : i + size] for i in range(len(padded) - size + 1))
        return grams

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        q = Counter(g for g in self._ngrams(query) if g in self._idf)
        if not q:
            return []
        qvec = {g: (1 + math.log(tf)) * self._idf[g] for g, tf in q.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores: dict[int, float] = defaultdict(float)
        for g, qv in qvec.items():
            for i, dv in self._postings[g]:
                scores[i] += (qv / qnorm) * dv
        return _top(scores, n)


class DenseRetriever:
    """Sentence-embedding retriever (needs ``sentence-transformers``; downloads the model on first use)."""

    name = "dense"
    lexical = False

    def __init__(
        self,
        chunks: Sequence[Chunk],
        model_name: str = "BAAI/bge-m3",
        cache_dir: Path | None = None,
        batch_size: int = 16,
    ):
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise MissingDependencyError(
                "Dense retrieval needs sentence-transformers: pip install -r requirements-ml.txt"
            ) from exc

        self._np = np
        self._model = SentenceTransformer(model_name)
        is_e5 = "e5" in model_name.lower()  # e5 models expect these prefixes
        self._q_prefix, d_prefix = ("query: ", "passage: ") if is_e5 else ("", "")
        texts = [d_prefix + c.dense_text for c in chunks]
        self._matrix = self._load_or_embed(texts, model_name, Path(cache_dir or CACHE_DIR), batch_size)

    def _load_or_embed(self, texts: list[str], model_name: str, cache_dir: Path, batch_size: int):
        np = self._np
        key = hashlib.sha256((model_name + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
        path = cache_dir / f"emb_{key}.npy"
        if path.exists():
            return np.load(path)
        matrix = self._model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        matrix = np.asarray(matrix, dtype="float32")
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, matrix)
        return matrix

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        if not query.strip():
            return []
        np = self._np
        q = self._model.encode([self._q_prefix + query], normalize_embeddings=True)[0]
        scores = self._matrix @ np.asarray(q, dtype="float32")
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order]


def build_retriever(name: str, chunks: Sequence[Chunk], config: PipelineConfig) -> Retriever:
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "char":
        return CharNgramRetriever(chunks)
    if name == "dense":
        return DenseRetriever(chunks, model_name=config.dense_model)
    raise ValueError(f"Unknown retriever '{name}' (expected bm25, char or dense)")


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank). Needs no score calibration,
    which matters because BM25, cosine and dense scores live on different scales."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
