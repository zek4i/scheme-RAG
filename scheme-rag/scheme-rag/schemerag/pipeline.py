"""The RAG pipeline: expand -> retrieve (one or more retrievers) -> fuse -> rerank -> generate."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import PipelineConfig
from .data import Chunk, load_chunks
from .errors import GenerationError
from .generate import ExtractiveGenerator, Generator, NO_ANSWER, make_generator
from .lexicon import expand_query, detect_concepts
from .textnorm import detect_language, normalize
from .rerank import CrossEncoderReranker
from .retrievers import Retriever, build_retriever, rrf_fuse
from .textnorm import detect_language, normalize


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


@dataclass
class Answer:
    query: str
    language: str
    answer: str
    hits: list[Hit]
    timings_ms: dict[str, float]
    generator: str
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "language": self.language,
            "answer": self.answer,
            "generator": self.generator,
            "warning": self.warning,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "sources": [
                {
                    "rank": h.rank,
                    "score": round(h.score, 5),
                    "chunk_id": h.chunk.id,
                    "scheme_id": h.chunk.scheme_id,
                    "lang": h.chunk.lang,
                    "section": h.chunk.section,
                    "title": h.chunk.title,
                    "heading": h.chunk.heading,
                    "text": h.chunk.body,
                    "source_url": h.chunk.source_url,
                }
                for h in self.hits
            ],
        }

def detect_scheme(query: str, chunks: Sequence[Chunk]) -> str | None:
    normalized_query = normalize(query)

    schemes = {
        chunk.scheme_id: chunk.aliases
        for chunk in chunks
    }

    for scheme_id, aliases in schemes.items():
        for alias in aliases:
            normalized_alias = normalize(alias)

            if normalized_alias in normalized_query:
                return scheme_id

    return None

def check_relevance(
    query: str,
    hits: list[Hit],
    all_chunks: Sequence[Chunk],
) -> bool:
    requested_scheme = detect_scheme(query, all_chunks)
    requested_intents = detect_concepts(query)

    for hit in hits:
        scheme_matches = (
        requested_scheme is not None
        and hit.chunk.scheme_id == requested_scheme
        )

        section_matches = (
            not requested_intents
            or hit.chunk.section in requested_intents
        )

        if scheme_matches and section_matches:
            return True

    return False

class RAGPipeline:
    def __init__(self, chunks: Sequence[Chunk], config: PipelineConfig | None = None):
        self.chunks = list(chunks)
        self.config = config or PipelineConfig()
        self._retrievers: list[Retriever] = [
            build_retriever(name, self.chunks, self.config) for name in self.config.retrievers
        ]
        self._reranker = CrossEncoderReranker(self.config.reranker_model) if self.config.rerank else None
        self._init_warning: str | None = None
        try:
            self._generator: Generator = make_generator(self.config.generator)
        except GenerationError as exc:
            self._generator = ExtractiveGenerator()
            self._init_warning = f"LLM generator unavailable ({exc}); using extractive answers."

    @classmethod
    def from_dir(cls, config: PipelineConfig | None = None, schemes_dir: Path | None = None) -> "RAGPipeline":
        return cls(load_chunks(schemes_dir), config)

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        cfg = self.config
        lexical_query = expand_query(query) if cfg.expand else query

        per_retriever: list[list[tuple[int, float]]] = []
        for retriever in self._retrievers:
            q = lexical_query if retriever.lexical else query
            per_retriever.append(retriever.search(q, cfg.candidates))

        if len(per_retriever) == 1:
            ranked = per_retriever[0]
        else:
            ranked = rrf_fuse([[idx for idx, _ in r] for r in per_retriever], k=cfg.rrf_k)

        if self._reranker is not None and ranked:
            pool = ranked[: cfg.candidates]
            scores = self._reranker.score(query, [self.chunks[i].dense_text for i, _ in pool])
            ranked = sorted(
                ((idx, s) for (idx, _), s in zip(pool, scores)), key=lambda kv: (-kv[1], kv[0])
            )

        return [Hit(self.chunks[idx], score, rank) for rank, (idx, score) in enumerate(ranked[:k], start=1)]

    def answer(self, query: str, k: int = 5) -> Answer:
        t0 = time.perf_counter()

        hits = self.retrieve(query, k)

        t1 = time.perf_counter()

        language = detect_language(query)
        warning = self._init_warning

        # Step 1: Check whether retrieved passages are relevant
        if not check_relevance(query, hits, self.chunks):

            # Step 2: Abstain if no relevant passages are found
            text = NO_ANSWER.get(language, NO_ANSWER["en"])
            generator_name = "abstention"

        else:
            # Step 3: Generate an answer using relevant passages
            try:
                text = self._generator.generate(
                    query,
                    [h.chunk for h in hits],
                    language
                )

                generator_name = self._generator.name

            except GenerationError as exc:

                # Step 4: Fall back to extractive generation if LLM fails
                text = ExtractiveGenerator().generate(
                    query,
                    [h.chunk for h in hits],
                    language
                )

                generator_name = "extractive(fallback)"

                warning = (
                    f"LLM call failed ({exc}); "
                    "showing the best retrieved passage instead."
                )

        t2 = time.perf_counter()

        return Answer(
            query=query,
            language=language,
            answer=text,
            hits=hits,
            generator=generator_name,
            warning=warning,
            timings_ms={
                "retrieve": (t1 - t0) * 1000,
                "generate": (t2 - t1) * 1000,
                "total": (t2 - t0) * 1000,
            },
        )
