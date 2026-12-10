"""A small hand-built lexicon for query expansion.

Idea: users ask about four "intents" (benefits / eligibility / documents / how to apply) in
many spellings and scripts ("kagaz", "दस्तावेज़", "పత్రాలు", "documents"). If a query contains
a trigger word for an intent, we append that intent's section headings in all three languages
so lexical retrievers can match the right section of the right-language chunk.

LIMITATION (be honest about this in your write-up): this lexicon is tiny and hand-written.
It will not generalise to phrasings it has never seen - that is exactly what the dense
retriever is for. Measure both, and report the difference.
"""
from __future__ import annotations

import re

from .textnorm import normalize, tokenize

CONCEPTS: dict[str, dict[str, list[str]]] = {
    "documents": {
        # ASCII triggers must match a whole token; non-ASCII triggers match as a token PREFIX
        # (handles Telugu/Hindi suffixes such as పత్రాలను, दस्तावेज़ों). Prefix a trigger with "="
        # to force an exact match - needed for short words that start longer, unrelated ones
        # (आयु "age" vs आयुष्मान "Ayushman").
        "triggers": [
            "document", "documents", "docs", "paper", "papers",
            "dastavez", "dastavej", "kagaz", "kagzat", "kaagaz", "kagajat", "kagaj",
            "patralu", "patram", "patramu",
            "दस्तावेज", "कागज", "పత్ర",
        ],
        "expansion": ["documents required", "आवश्यक दस्तावेज", "అవసరమైన పత్రాలు"],
    },
    "eligibility": {
        "triggers": [
            "eligible", "eligibility", "qualify", "qualifies", "who", "whom", "age",
            "umar", "umra", "aayu", "ayu", "vayasu", "vayassu",
            "patrata", "patra", "yogya", "yogyata", "kaun",
            "evaru", "evariki", "evarikaina", "arhata", "arhulu", "arhat",
            "पात्र", "योग्य", "कौन", "=आयु", "उम्र", "అర్హ", "ఎవర", "వయసు", "వయస్స",
        ],
        "expansion": ["eligibility", "पात्रता", "అర్హత"],
    },
    "apply": {
        "triggers": [
            "apply", "application", "applying", "register", "registration",
            "enrol", "enroll", "enrolment", "enrollment",
            "darakhastu", "dharakhastu", "aavedan", "avedan", "aavedhan",
            "panjikaran", "namankan", "kaise", "kaisey",
            "banwaye", "banwana", "banvaye", "banvana", "ela", "teeskovali", "tisukovali",
            "आवेदन", "पंजीकरण", "नामांकन", "कैसे", "బనవా", "దరఖాస్త", "నమోదు", "ఎలా",
        ],
        "expansion": ["how to apply", "आवेदन कैसे करें", "దరఖాస్తు విధానం"],
    },
    "benefits": {
        "triggers": [
            "benefit", "benefits", "amount", "cover", "coverage", "much",
            "labh", "fayda", "fayde", "kitna", "kitni", "kitne", "paisa", "paise",
            "rupaye", "rashi", "entha", "enta", "labham", "prayojanalu", "prayojanam",
            "लाभ", "फायदा", "कितन", "रुपय", "राशि", "ప్రయోజన", "లబ్ధి", "ఎంత",
        ],
        "expansion": ["benefits", "लाभ", "ప్రయోజనాలు"],
    },
}

# Multi-word cues that single-token triggers cannot express.
_PHRASE_TRIGGERS: dict[str, list[re.Pattern[str]]] = {
    "apply": [re.compile(r"\bhow (?:to|do i|can i|should i)\b")],
}

# "kaun se / कौन से" means "which", not "who" - strip it before looking for the "who" trigger.
_PHRASE_STRIPS = [
    re.compile(r"कौन\s*(?:से|सा|सी)(?![\wऀ-ॿ])"),
    re.compile(r"\bkaun\s*(?:se|sa|si)\b"),
]

_EXACT_TRIGGERS: dict[str, set[str]] = {}
_PREFIX_TRIGGERS: list[tuple[str, str]] = []
for _concept, _spec in CONCEPTS.items():
    for _trigger in _spec["triggers"]:
        _exact = _trigger.startswith("=")
        _norm = normalize(_trigger.lstrip("="))
        if _exact or _norm.isascii():
            _EXACT_TRIGGERS.setdefault(_norm, set()).add(_concept)
        else:
            _PREFIX_TRIGGERS.append((_norm, _concept))


def detect_concepts(query: str) -> list[str]:
    text = normalize(query)
    for pattern in _PHRASE_STRIPS:
        text = pattern.sub(" ", text)
    found: set[str] = set()
    for concept, patterns in _PHRASE_TRIGGERS.items():
        if any(p.search(text) for p in patterns):
            found.add(concept)
    for token in tokenize(text):
        found.update(_EXACT_TRIGGERS.get(token, ()))
        for prefix, concept in _PREFIX_TRIGGERS:
            if token.startswith(prefix):
                found.add(concept)
    return [c for c in CONCEPTS if c in found]  # stable order


def expand_query(query: str) -> str:
    concepts = detect_concepts(query)
    if not concepts:
        return query
    extra = " ".join(" ".join(CONCEPTS[c]["expansion"]) for c in concepts)
    return f"{query} {extra}"
