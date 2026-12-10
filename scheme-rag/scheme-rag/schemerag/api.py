"""FastAPI service.

Run:  uvicorn schemerag.api:app --reload
Env:  SCHEMERAG_PRESET (default hybrid+expand), SCHEMERAG_GENERATOR (extractive | llm)
"""
from __future__ import annotations

import os
from dataclasses import replace
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import PRESETS
from .errors import MissingDependencyError
from .pipeline import RAGPipeline

DEFAULT_PRESET = os.getenv("SCHEMERAG_PRESET", "hybrid+expand")
DEFAULT_GENERATOR = os.getenv("SCHEMERAG_GENERATOR", "extractive")

app = FastAPI(title="Scheme RAG", version="0.1.0", description="Multilingual RAG over Indian government schemes")


class QueryRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500, examples=["pm kisaan ke liye kya documents chahiye"])
    k: int = Field(5, ge=1, le=10)
    preset: str | None = Field(None, description="One of GET /presets; defaults to SCHEMERAG_PRESET")


@lru_cache(maxsize=4)
def _pipeline(preset: str, generator: str) -> RAGPipeline:
    return RAGPipeline.from_dir(replace(PRESETS[preset], generator=generator))


def _get(preset: str | None) -> RAGPipeline:
    name = preset or DEFAULT_PRESET
    if name not in PRESETS:
        raise HTTPException(status_code=422, detail=f"Unknown preset '{name}'. Choose from {list(PRESETS)}")
    try:
        return _pipeline(name, DEFAULT_GENERATOR)
    except MissingDependencyError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "preset": DEFAULT_PRESET, "generator": DEFAULT_GENERATOR}


@app.get("/presets")
def presets() -> list[str]:
    return list(PRESETS)


@app.post("/search")
def search(req: QueryRequest) -> dict:
    pipeline = _get(req.preset)
    result = pipeline.answer(req.query, req.k).to_dict()
    return {"query": result["query"], "language": result["language"], "sources": result["sources"],
            "timings_ms": result["timings_ms"]}


@app.post("/ask")
def ask(req: QueryRequest) -> dict:
    return _get(req.preset).answer(req.query, req.k).to_dict()
