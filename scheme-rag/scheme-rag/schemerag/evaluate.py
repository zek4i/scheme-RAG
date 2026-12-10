"""Evaluation harness: retrieval quality + latency per pipeline preset, broken down by query language.

Relevance rule: a retrieved chunk is correct if it comes from the labelled scheme AND the labelled
section, in ANY language. So a Hinglish query answered by the Hindi or the English chunk both count -
cross-lingual retrieval is part of what we want to measure.

Run:  python -m schemerag.evaluate            (lexical presets only)
      python -m schemerag.evaluate --all      (also dense / rerank presets if installed)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import EVAL_PATH, PRESETS, RESULTS_DIR, needs_ml
from .data import Chunk, load_chunks
from .errors import MissingDependencyError
from .pipeline import RAGPipeline

KS = (1, 3, 5)
BUCKET_ORDER = ("en", "hi", "te", "hinglish", "tenglish")


@dataclass(frozen=True)
class Question:
    text: str
    scheme: str
    section: str
    bucket: str


def load_questions(path: Path | None = None) -> list[Question]:
    path = Path(path) if path else EVAL_PATH
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            questions.append(Question(row["q"], row["scheme"], row["section"], row["bucket"]))
        except (json.JSONDecodeError, KeyError) as exc:
            raise ValueError(f"{path}:{line_no}: bad eval row ({exc})") from exc
    return questions


def is_relevant(chunk: Chunk, question: Question) -> bool:
    return chunk.scheme_id == question.scheme and chunk.section == question.section


def evaluate(pipeline: RAGPipeline, questions: list[Question], depth: int = 10) -> dict[str, Any]:
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        hits = pipeline.retrieve(q.text, depth)
        latency_ms = (time.perf_counter() - t0) * 1000
        first = next((h.rank for h in hits if is_relevant(h.chunk, q)), None)
        rows.append(
            {
                "q": q,
                "first_rank": first,
                "scheme_at_1": bool(hits) and hits[0].chunk.scheme_id == q.scheme,
                "latency_ms": latency_ms,
                "top3": [h.chunk.id for h in hits[:3]],
            }
        )

    def recall_at(k: int, subset: list[dict[str, Any]]) -> float:
        return float(np.mean([r["first_rank"] is not None and r["first_rank"] <= k for r in subset]))

    lat = np.array([r["latency_ms"] for r in rows])
    metrics: dict[str, Any] = {f"recall@{k}": recall_at(k, rows) for k in KS}
    metrics["mrr@10"] = float(np.mean([1 / r["first_rank"] if r["first_rank"] else 0.0 for r in rows]))
    metrics["scheme@1"] = float(np.mean([r["scheme_at_1"] for r in rows]))
    metrics["latency_p50_ms"] = float(np.percentile(lat, 50))
    metrics["latency_p95_ms"] = float(np.percentile(lat, 95))

    by_bucket = {}
    for bucket in sorted({r["q"].bucket for r in rows}, key=_bucket_key):
        subset = [r for r in rows if r["q"].bucket == bucket]
        by_bucket[bucket] = {"n": len(subset), "recall@1": recall_at(1, subset), "recall@3": recall_at(3, subset)}

    failures = [
        {
            "query": r["q"].text,
            "bucket": r["q"].bucket,
            "gold": f"{r['q'].scheme} / {r['q'].section}",
            "top3": r["top3"],
        }
        for r in rows
        if r["first_rank"] is None or r["first_rank"] > 3
    ]
    return {"n": len(rows), "metrics": metrics, "by_bucket": by_bucket, "failures": failures}


def _bucket_key(bucket: str) -> int:
    return BUCKET_ORDER.index(bucket) if bucket in BUCKET_ORDER else len(BUCKET_ORDER)


def format_markdown(results: dict[str, dict[str, Any]], skipped: dict[str, str], n_chunks: int) -> str:
    n_q = next(iter(results.values()))["n"] if results else 0
    lines = [
        "# Evaluation results",
        "",
        f"{n_q} questions · {n_chunks} chunks · relevance = same scheme AND same section (any language).",
        "",
        "## Overall",
        "",
        "| Preset | R@1 | R@3 | R@5 | MRR@10 | Scheme@1 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, res in results.items():
        m = res["metrics"]
        lines.append(
            f"| {name} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | "
            f"{m['mrr@10']:.2f} | {m['scheme@1']:.2f} | {m['latency_p50_ms']:.1f} | {m['latency_p95_ms']:.1f} |"
        )

    buckets = sorted({b for res in results.values() for b in res["by_bucket"]}, key=_bucket_key)
    lines += ["", "## Recall@3 by query language", "", "| Preset | " + " | ".join(buckets) + " |"]
    lines.append("|---|" + "---|" * len(buckets))
    for name, res in results.items():
        cells = [f"{res['by_bucket'][b]['recall@3']:.2f}" if b in res["by_bucket"] else "-" for b in buckets]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    if skipped:
        lines += ["", "## Skipped presets", ""]
        lines += [f"- **{name}**: {reason}" for name, reason in skipped.items()]

    lines += ["", "## Failures (not in top 3)", ""]
    for name, res in results.items():
        lines.append(f"### {name} ({len(res['failures'])})")
        lines.append("")
        for f in res["failures"][:20]:
            lines.append(f"- [{f['bucket']}] {f['query']} — gold `{f['gold']}`, got {', '.join(f['top3']) or 'nothing'}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval presets on the labelled question set.")
    parser.add_argument("--presets", nargs="*", help=f"Which presets to run. Available: {', '.join(PRESETS)}")
    parser.add_argument("--all", action="store_true", help="Also try presets that need sentence-transformers")
    parser.add_argument("--questions", type=Path, default=EVAL_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    names = args.presets or [p for p, c in PRESETS.items() if args.all or not needs_ml(c)]
    unknown = [n for n in names if n not in PRESETS]
    if unknown:
        parser.error(f"unknown preset(s): {', '.join(unknown)}")

    chunks = load_chunks()
    questions = load_questions(args.questions)
    results: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    for name in names:
        try:
            pipeline = RAGPipeline(chunks, PRESETS[name])
        except MissingDependencyError as exc:
            skipped[name] = str(exc)
            continue
        results[name] = evaluate(pipeline, questions)

    args.out.mkdir(parents=True, exist_ok=True)
    report = format_markdown(results, skipped, len(chunks))
    (args.out / "results.md").write_text(report, encoding="utf-8")
    (args.out / "results.json").write_text(
        json.dumps({"results": results, "skipped": skipped}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report)
    print(f"\nWrote {args.out / 'results.md'} and {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
