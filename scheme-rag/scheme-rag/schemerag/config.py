"""Paths, language/section constants and named pipeline presets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SCHEMES_DIR = DATA_DIR / "schemes"
EVAL_PATH = DATA_DIR / "eval" / "questions.jsonl"
CACHE_DIR = ROOT / ".cache"
RESULTS_DIR = ROOT / "results"

SECTIONS = ("benefits", "eligibility", "documents", "apply")

# Localised section headings. They are part of the indexed text, so a query such as
# "which documents are needed" can match the heading of the right section.
# To add a language: add an entry here and a block per scheme JSON file.
HEADINGS: dict[str, dict[str, str]] = {
    "en": {
        "benefits": "Benefits",
        "eligibility": "Eligibility",
        "documents": "Documents required",
        "apply": "How to apply",
    },
    "hi": {
        "benefits": "लाभ",
        "eligibility": "पात्रता",
        "documents": "आवश्यक दस्तावेज़",
        "apply": "आवेदन कैसे करें",
    },
    "te": {
        "benefits": "ప్రయోజనాలు",
        "eligibility": "అర్హత",
        "documents": "అవసరమైన పత్రాలు",
        "apply": "దరఖాస్తు విధానం",
    },
}


@dataclass(frozen=True)
class PipelineConfig:
    """What the pipeline is made of. Every field is something you can ablate in the eval."""

    retrievers: tuple[str, ...] = ("bm25", "char")  # any of: bm25, char, dense
    expand: bool = True  # lexicon-based query expansion (lexical retrievers only)
    rerank: bool = False  # cross-encoder reranking of fused candidates
    candidates: int = 20  # candidates pulled from each retriever
    rrf_k: int = 60  # reciprocal-rank-fusion constant
    dense_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    generator: str = "extractive"  # extractive | llm


PRESETS: dict[str, PipelineConfig] = {
    "bm25": PipelineConfig(retrievers=("bm25",), expand=False),
    "char": PipelineConfig(retrievers=("char",), expand=False),
    "hybrid": PipelineConfig(retrievers=("bm25", "char"), expand=False),
    "hybrid+expand": PipelineConfig(retrievers=("bm25", "char"), expand=True),
    # The presets below need `pip install -r requirements-ml.txt` (they download models).
    "dense": PipelineConfig(retrievers=("dense",), expand=False),
    "hybrid+dense": PipelineConfig(retrievers=("bm25", "char", "dense"), expand=True),
    "hybrid+dense+rerank": PipelineConfig(
        retrievers=("bm25", "char", "dense"), expand=True, rerank=True
    ),
}


def needs_ml(config: PipelineConfig) -> bool:
    return "dense" in config.retrievers or config.rerank
