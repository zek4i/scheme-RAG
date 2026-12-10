"""Answer generation.

* ``ExtractiveGenerator`` - no model, returns the best retrieved passage. Works offline, great for
  isolating retrieval quality in evals.
* ``LLMGenerator`` - grounded generation through Anthropic's SDK or any OpenAI-compatible endpoint
  (OpenAI, Gemini's compatibility endpoint, Groq, a local Ollama/vLLM server, ...). Configured by env vars.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol, Sequence

from .data import Chunk
from .errors import GenerationError

NO_ANSWER = {
    "en": "I couldn't find this in the scheme documents. Please check the official scheme portal.",
    "hi": "यह जानकारी योजना दस्तावेज़ों में नहीं मिली। कृपया आधिकारिक योजना पोर्टल देखें।",
    "te": "ఈ సమాచారం పథక పత్రాలలో కనుగొనబడలేదు. దయచేసి అధికారిక పథక పోర్టల్‌ను చూడండి.",
}

ANSWER_LANGUAGE = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "te": "Telugu (Telugu script)",
    "hinglish": "simple English",
    "tenglish": "simple English",
}

SYSTEM_PROMPT = (
    "You answer questions about Indian government schemes using ONLY the numbered context passages.\n"
    "Rules:\n"
    "1. Reply in the requested answer language.\n"
    "2. Cite the passages you used like [1] or [2].\n"
    "3. If the passages do not contain the answer, say so and suggest checking the official portal. "
    "Never guess amounts, ages, dates or eligibility rules.\n"
    "4. Be brief: 2-4 sentences, or a short list for documents."
)


def _ui_lang(language: str) -> str:
    return language if language in ("en", "hi", "te") else "en"


class Generator(Protocol):
    name: str

    def generate(self, query: str, chunks: Sequence[Chunk], language: str) -> str: ...


class ExtractiveGenerator:
    name = "extractive"

    def generate(self, query: str, chunks: Sequence[Chunk], language: str) -> str:
        lang = _ui_lang(language)
        if not chunks:
            return NO_ANSWER[lang]
        top = list(chunks[:3])
        best = next((c for c in top if c.lang == lang), top[0])
        return f"{best.title} — {best.heading}\n{best.body} [{top.index(best) + 1}]"


def build_user_prompt(query: str, chunks: Sequence[Chunk], language: str) -> str:
    context = "\n\n".join(
        f"[{i}] {c.title} — {c.heading} ({c.lang})\n{c.body}" for i, c in enumerate(chunks, start=1)
    )
    answer_lang = ANSWER_LANGUAGE.get(language, "English")
    return f"Context:\n{context}\n\nQuestion: {query}\nAnswer language: {answer_lang}"


class LLMGenerator:
    name = "llm"

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 400,
    ):
        self.provider, self.model = provider, model
        self.base_url, self.api_key, self.max_tokens = base_url, api_key, max_tokens

    @classmethod
    def from_env(cls) -> "LLMGenerator":
        provider = os.getenv("SCHEMERAG_PROVIDER", "anthropic").lower()
        if provider not in ("anthropic", "openai"):
            raise GenerationError("SCHEMERAG_PROVIDER must be 'anthropic' or 'openai'")
        model = os.getenv("SCHEMERAG_MODEL") or ("claude-sonnet-5-5" if provider == "anthropic" else "")
        if not model:
            raise GenerationError("Set SCHEMERAG_MODEL for the 'openai' (OpenAI-compatible) provider")
        return cls(
            provider=provider,
            model=model,
            base_url=os.getenv("SCHEMERAG_BASE_URL") or "https://api.openai.com/v1",
            api_key=os.getenv("SCHEMERAG_API_KEY") or os.getenv("OPENAI_API_KEY"),
        )

    def generate(self, query: str, chunks: Sequence[Chunk], language: str) -> str:
        if not chunks:
            return NO_ANSWER[_ui_lang(language)]
        prompt = build_user_prompt(query, chunks, language)
        try:
            if self.provider == "anthropic":
                return self._anthropic(prompt)
            return self._openai_compatible(prompt)
        except GenerationError:
            raise
        except Exception as exc:  # network, auth, missing SDK, bad JSON ...
            raise GenerationError(f"{type(exc).__name__}: {exc}") from exc

    def _anthropic(self, prompt: str) -> str:
        import anthropic  # pip install anthropic; reads ANTHROPIC_API_KEY

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()

    def _openai_compatible(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            (self.base_url or "").rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"].strip()


def make_generator(kind: str) -> Generator:
    if kind == "extractive":
        return ExtractiveGenerator()
    if kind == "llm":
        return LLMGenerator.from_env()
    raise ValueError(f"Unknown generator '{kind}' (expected extractive or llm)")
