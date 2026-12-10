"""Gradio demo - also the entry point for a Hugging Face Space (`python app.py`).

Env:  SCHEMERAG_PRESET (default hybrid+expand), SCHEMERAG_GENERATOR (extractive | llm)
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import replace
from functools import lru_cache

import gradio as gr

from schemerag.config import PRESETS, needs_ml
from schemerag.errors import MissingDependencyError
from schemerag.pipeline import RAGPipeline

GENERATOR = os.getenv("SCHEMERAG_GENERATOR", "extractive")
HAS_ML = importlib.util.find_spec("sentence_transformers") is not None
CHOICES = [name for name, cfg in PRESETS.items() if HAS_ML or not needs_ml(cfg)]
DEFAULT = os.getenv("SCHEMERAG_PRESET", "hybrid+expand")
if DEFAULT not in CHOICES:
    DEFAULT = CHOICES[0]

EXAMPLES = [
    ["pm kisaan ke liye kya documents chahiye"],
    ["ఉజ్వల యోజనకు ఎలా దరఖాస్తు చేయాలి?"],
    ["What is the age limit to join Atal Pension Yojana?"],
    ["ayushman card ela teeskovali"],
    ["सुकन्या समृद्धि खाता कौन खोल सकता है?"],
]


@lru_cache(maxsize=4)
def _pipeline(preset: str) -> RAGPipeline:
    return RAGPipeline.from_dir(replace(PRESETS[preset], generator=GENERATOR))


def ask(query: str, preset: str):
    if not query or not query.strip():
        return "Please type a question.", []
    try:
        result = _pipeline(preset).answer(query, k=5)
    except MissingDependencyError as exc:
        return f"**{preset}** needs extra packages: {exc}", []
    rows = [[h.rank, round(h.score, 4), h.chunk.id, h.chunk.title, h.chunk.heading] for h in result.hits]
    meta = f"_detected: **{result.language}** · {result.timings_ms['total']:.0f} ms · generator: {result.generator}_"
    if result.warning:
        meta += f"\n\n⚠️ {result.warning}"
    return f"{result.answer}\n\n{meta}", rows


with gr.Blocks(title="Scheme RAG") as demo:
    gr.Markdown(
        "# Government scheme assistant (English · हिन्दी · తెలుగు)\n"
        "Ask in any of these languages, or in romanised Hindi/Telugu. "
        "Answers come only from the scheme documents - always verify on the official portal."
    )
    with gr.Row():
        query = gr.Textbox(label="Your question", scale=4)
        preset = gr.Dropdown(CHOICES, value=DEFAULT, label="Retrieval preset", scale=1)
    button = gr.Button("Ask", variant="primary")
    answer = gr.Markdown()
    sources = gr.Dataframe(headers=["rank", "score", "chunk", "scheme", "section"], label="Retrieved passages")
    gr.Examples(EXAMPLES, inputs=[query])
    button.click(ask, [query, preset], [answer, sources])
    query.submit(ask, [query, preset], [answer, sources])

if __name__ == "__main__":
    demo.launch()
