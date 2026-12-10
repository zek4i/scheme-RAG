import pytest

from schemerag.config import PRESETS, PipelineConfig
from schemerag.data import load_chunks
from schemerag.errors import GenerationError
from schemerag.generate import LLMGenerator
from schemerag.lexicon import detect_concepts, expand_query
from schemerag.pipeline import RAGPipeline
from schemerag.retrievers import rrf_fuse


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


@pytest.fixture(scope="module")
def pipeline(chunks):
    return RAGPipeline(chunks, PRESETS["hybrid+expand"])


def test_rrf_prefers_documents_ranked_well_by_both_rankers():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]])
    assert [idx for idx, _ in fused][:2] == [1, 3]


# ---- lexicon -------------------------------------------------------------------------------

def test_ayushman_is_not_mistaken_for_the_word_age():
    # Regression: the Hindi trigger "आयु" (age) used to prefix-match "आयुष्मान" (Ayushman).
    assert detect_concepts("आयुष्मान कार्ड के लिए कौन से कागज चाहिए?") == ["documents"]


def test_which_vs_who_in_hindi_and_romanised():
    assert "eligibility" not in detect_concepts("कौन से दस्तावेज़ चाहिए")
    assert "eligibility" in detect_concepts("कौन खोल सकता है")
    assert "eligibility" not in detect_concepts("mudra loan ke liye kaunse kagaz lagenge")


def test_telugu_suffixes_and_how_to_phrases_trigger_intents():
    assert detect_concepts("దరఖాస్తును ఎక్కడ సమర్పించాలి") == ["apply"]
    assert detect_concepts("How do I get an Ayushman card?") == ["apply"]


def test_expand_query_adds_headings_in_three_languages():
    expanded = expand_query("pm kisaan ke liye kya documents chahiye")
    assert "आवश्यक दस्तावेज" in expanded and "అవసరమైన పత్రాలు" in expanded
    assert expand_query("hello") == "hello"


# ---- pipeline ------------------------------------------------------------------------------

def test_top_hit_is_right_scheme_and_section(pipeline):
    top = pipeline.retrieve("documents required for PM-KISAN", k=3)[0].chunk
    assert (top.scheme_id, top.section) == ("pm_kisan", "documents")


def test_cross_script_alias_finds_scheme(pipeline):
    top = pipeline.retrieve("सुकन्या समृद्धि खाता कौन खोल सकता है?", k=1)[0].chunk
    assert (top.scheme_id, top.section) == ("sukanya", "eligibility")


def test_empty_query_returns_nothing_and_a_polite_answer(pipeline):
    assert pipeline.retrieve("", k=5) == []
    answer = pipeline.answer("???")
    assert answer.hits == [] and "official" in answer.answer.lower()


def test_extractive_answer_cites_a_source_and_reports_timings(pipeline):
    answer = pipeline.answer("What is the age limit to join Atal Pension Yojana?")
    assert answer.answer.rstrip().endswith("]")
    assert {"retrieve", "generate", "total"} <= set(answer.timings_ms)
    assert answer.to_dict()["sources"][0]["chunk_id"]


def test_llm_misconfiguration_falls_back_to_extractive(chunks, monkeypatch):
    monkeypatch.setenv("SCHEMERAG_PROVIDER", "openai")
    monkeypatch.delenv("SCHEMERAG_MODEL", raising=False)
    pipe = RAGPipeline(chunks, PipelineConfig(retrievers=("bm25",), generator="llm"))
    answer = pipe.answer("Who is eligible for Ayushman Bharat?")
    assert answer.warning and answer.generator == "extractive"


def test_llm_call_failure_falls_back_to_extractive(chunks, monkeypatch):
    def boom(self, query, chunks, language):
        raise GenerationError("network down")

    monkeypatch.setenv("SCHEMERAG_PROVIDER", "openai")
    monkeypatch.setenv("SCHEMERAG_MODEL", "some-model")
    monkeypatch.setattr(LLMGenerator, "generate", boom)
    pipe = RAGPipeline(chunks, PipelineConfig(retrievers=("bm25",), generator="llm"))
    answer = pipe.answer("Who is eligible for Ayushman Bharat?")
    assert answer.generator == "extractive(fallback)" and "network down" in answer.warning
