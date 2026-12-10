# Scheme RAG — multilingual RAG over Indian government schemes

Ask about Indian government schemes in **English, हिन्दी, తెలుగు, or romanised Hindi/Telugu** ("pm kisaan ke liye kya documents chahiye") and get an answer grounded in the scheme documents, with the retrieved passages shown.

The point of this repo is not the chatbot. It is the **evaluation harness**: every retrieval choice (BM25, character n-grams, hybrid fusion, query expansion, dense embeddings, reranking) is a named preset you can measure per query language.

## Status: what has and hasn't been run

| Part | State |
|---|---|
| BM25, char n-gram, hybrid (RRF), query expansion, eval harness, 28 tests | **Run and passing** |
| Dense retrieval (BGE-M3), cross-encoder reranker | Written, **not run** (needs `requirements-ml.txt`; the build sandbox had no network) |
| LLM answer generation (Anthropic / OpenAI-compatible) | Written, fallback logic tested with mocks, **never called a real model** |
| FastAPI service (`schemerag/api.py`), Gradio UI (`app.py`) | Written, syntax-checked, **never started** |

Expect to fix small things the first time you run the "not run" rows. That is normal, and a good first debugging session.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # numpy + pytest: enough for everything marked "run"
pytest                                     # 28 tests
python -m schemerag.evaluate               # lexical presets -> results/results.md

pip install -r requirements.txt            # API + UI
python app.py                              # Gradio demo
uvicorn schemerag.api:app --reload         # REST API: POST /ask, POST /search, GET /presets

pip install -r requirements-ml.txt         # dense + reranker (downloads models)
python -m schemerag.evaluate --all
```

LLM answers: `pip install anthropic`, set `ANTHROPIC_API_KEY`, `SCHEMERAG_GENERATOR=llm` (see `.env.example`; any OpenAI-compatible endpoint also works).

## Layout

```
schemerag/
  textnorm.py    Indic-safe tokenisation, nukta/digit normalisation, language detection
  lexicon.py     hand-built intent lexicon for query expansion
  data.py        JSON -> one chunk per (scheme, language, section)
  retrievers.py  BM25, char-ngram TF-IDF, dense (optional), RRF fusion
  rerank.py      optional cross-encoder
  generate.py    extractive + LLM generators
  pipeline.py    expand -> retrieve -> fuse -> rerank -> generate (+ timings)
  evaluate.py    recall@k, MRR, latency, per-language breakdown, failure list
  api.py         FastAPI
app.py           Gradio / Hugging Face Space entry point
data/schemes/    8 schemes x (en, hi, te) x (benefits, eligibility, documents, apply)
data/eval/       questions.jsonl (50, used while building) + heldout.jsonl (20, written afterwards)
tests/
```

## How it works

- **Chunking by section.** Each section of a scheme is one self-contained answer unit; this beats fixed-size splitting for short structured documents.
- **Index text** = title + cross-script aliases ("Kisan Samman Nidhi", "किसान सम्मान निधि", "కిసాన్ సమ్మాన్ నిధి") + localised heading + body. Aliases let a query in one script find the scheme in any language.
- **Two lexical retrievers.** BM25 over words, and TF-IDF over character 3/4-grams, which absorbs Telugu/Hindi suffixes and romanised spelling variation without a stemmer.
- **Fusion.** Reciprocal Rank Fusion, so no score calibration across retrievers.
- **Query expansion.** If a query hints at an intent (documents / eligibility / apply / benefits), append that intent's headings in all three languages.
- **Relevance rule in the eval.** A hit is correct if the chunk has the right scheme *and* section, in any language, so cross-lingual retrieval counts.

## Results on the bundled data — read before quoting

Recall@1 / Recall@3 / MRR@10:

| Preset | Dev set (50 q, used while building) | Held-out (20 q, written afterwards) |
|---|---|---|
| bm25 | 0.70 / 0.94 / 0.82 | 0.65 / 0.90 / 0.78 |
| char | 0.64 / 0.90 / 0.78 | 0.75 / 0.90 / 0.83 |
| hybrid | 0.66 / 0.94 / 0.80 | 0.65 / 1.00 / 0.80 |
| hybrid+expand | 0.96 / 1.00 / 0.98 | 0.75 / 1.00 / 0.86 |

What this does and doesn't show:

- **The dev-set jump from query expansion (0.66 → 0.96 R@1) is inflated.** I wrote the lexicon and the dev questions together, so the lexicon contains words from those questions. On the held-out set the gain is 0.65 → 0.75. That smaller number is the more honest one, and with 20 questions it is still noisy.
- **Recall@3 is saturated.** With 8 schemes and 96 chunks, finding the right scheme is trivial (Scheme@1 ≈ 1.0) and the only hard part is picking the right section. Use R@1 and MRR to compare presets.
- **Latency is sub-millisecond** because the corpus is tiny. It says nothing about scale.
- **The corpus is my condensed summaries**, written for testing, not official text. Facts (amounts, age limits, dates) change; verify against the `source_url` in each JSON before relying on them. Hindi and Telugu text should be reviewed by a native speaker.

So treat the numbers above as a smoke test that the harness works, not as a benchmark.

## Turning this into a real resume project

1. **Replace the sample corpus** with official documents (guidelines PDFs, portal FAQs; check each site's terms). Aim for hundreds of chunks so retrieval is no longer trivial.
2. **Build a bigger eval set first**: 100+ questions, written *before* you tune anything, with a dev/test split you do not look at until the end. Include messy real phrasing from people who actually ask these questions.
3. **Run the dense presets** (`--all`). The expected story is that dense retrieval handles phrasings the hand-built lexicon cannot; measure whether that is true here, and report it either way.
4. **Do error analysis.** `results/results.md` lists every miss; categorise them (wrong scheme, wrong section, script mismatch) and fix the biggest bucket.
5. **Evaluate answers, not just retrieval.** The extractive generator never hallucinates, so it hides that problem. With an LLM generator, score faithfulness and correctness on a sample you check by hand.
6. **Deploy** (Hugging Face Space or any host), record real p95 latency and cost per query, and write down what failed and what you changed.

Only claim numbers you measured on step 2's test split.

## Adding a scheme or a language

- **Scheme:** copy any file in `data/schemes/`, change `id`, `aliases`, `source_url` and the text. `load_chunks` rejects missing sections.
- **Language:** add its headings to `HEADINGS` in `schemerag/config.py`, add a language block to each scheme file, and extend the stopwords in `textnorm.py` and the triggers in `lexicon.py` if you use the lexical presets.
