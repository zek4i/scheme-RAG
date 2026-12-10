from pathlib import Path

import pytest

from schemerag.config import PRESETS, SECTIONS
from schemerag.data import load_chunks
from schemerag.evaluate import BUCKET_ORDER, evaluate, is_relevant, load_questions
from schemerag.pipeline import RAGPipeline

HELDOUT = Path(__file__).resolve().parent.parent / "data" / "eval" / "heldout.jsonl"


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


@pytest.mark.parametrize("path", [None, HELDOUT])
def test_eval_labels_point_at_real_schemes_and_sections(chunks, path):
    schemes = {c.scheme_id for c in chunks}
    questions = load_questions(path)
    assert questions
    for q in questions:
        assert q.scheme in schemes, q
        assert q.section in SECTIONS, q
        assert q.bucket in BUCKET_ORDER, q


def test_relevance_ignores_language(chunks):
    q = load_questions()[0]  # PM-KISAN documents, asked in English
    matches = [c for c in chunks if is_relevant(c, q)]
    assert {c.lang for c in matches} == {"en", "hi", "te"}


def test_every_bucket_is_represented():
    assert {q.bucket for q in load_questions()} == set(BUCKET_ORDER)


def test_expansion_helps_and_the_bundled_set_does_not_regress(chunks):
    questions = load_questions()
    plain = evaluate(RAGPipeline(chunks, PRESETS["hybrid"]), questions)["metrics"]
    expanded = evaluate(RAGPipeline(chunks, PRESETS["hybrid+expand"]), questions)["metrics"]
    assert {"recall@1", "recall@3", "recall@5", "mrr@10", "scheme@1", "latency_p95_ms"} <= set(expanded)
    assert expanded["recall@3"] >= 0.9
    assert expanded["recall@1"] >= plain["recall@1"]
