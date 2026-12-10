"""Normalisation, tokenisation and language detection for en / hi / te (+ romanised variants).

Two things here are easy to get wrong with Indic scripts and are worth knowing about:

1. Python's ``\\w`` does not match combining vowel signs (matras), so a naive
   ``re.findall(r"\\w+", ...)`` chops Hindi/Telugu words into fragments.
2. The same word can be spelled with or without a nukta (``ज़`` vs ``ज``) or with
   chandrabindu vs anusvara (``कहाँ`` vs ``कहां``); users are inconsistent.
"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = {ord(c): None for c in "​‌‍⁠﻿"}
_DIGITS = {0x0966 + i: 0x30 + i for i in range(10)}  # Devanagari digits -> ASCII
_DIGITS.update({0x0C66 + i: 0x30 + i for i in range(10)})  # Telugu digits -> ASCII
_NUKTA = "़"
_CHANDRABINDU = "ँ"
_ANUSVARA = "ं"
_NUMBER_COMMA = re.compile(r"(?<=\d),(?=\d)")

# Indic blocks listed explicitly; U+0964/U+0965 (danda) are deliberately excluded.
TOKEN_RE = re.compile(r"[\wऀ-ॣ०-ॿఀ-౿]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ZERO_WIDTH)
    text = text.translate(_DIGITS)
    text = text.replace(_NUKTA, "").replace(_CHANDRABINDU, _ANUSVARA)
    text = text.replace("₹", " rs ")
    text = _NUMBER_COMMA.sub("", text)  # "6,000" -> "6000"
    return text.casefold()


_STOP_RAW = """
a an the is are was were be been am do does did can could should would will shall may might
i me my we our you your it its to for of in on at by with from and or if as that this these
those what which who whom how when where why under into than then so also not any all each
have has had about there their they them he she his her up out over only such per get
के की का को में मे से है हैं था थे क्या कौन कैसे और या पर लिए कि एक यह वह तो भी कर करें करना
करता सकता सकती सकते होता होती होते चाहिए कितना कितनी कितने क्यों कब कहाँ कहां
ke ka ko mein se hai hain hota hoti hote kya kaise kaun kaunse kitna kitni kitne liye aur ya
par kar kare karen karna sakta sakte sakti chahiye lagta lagte lagenge milta milte tak bhi toh
ki lo ni ku ela entha enta evaru evariki kavali cheyali untundi vastundi vachu teravachu
cheravachu teeskovali kosam ye
ఏ ఎలా కోసం లో కి కు ను యొక్క మరియు అని ఒక ఈ ఆ కింద వరకు ఎంత ఎవరు ఎవరికి
""".split()

STOPWORDS = frozenset(normalize(w) for w in _STOP_RAW)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


# Marker words used only to guess whether a Latin-script query is romanised Hindi / Telugu.
_ROMAN_HI = frozenset(
    "kya kaise kaisey kaun kaunse kitna kitni kitne hai hain mein ke ka ko liye chahiye kare "
    "karen sakte sakta sakti lagta lagte lagenge milta milte banwaye banwana nahi kab kahan".split()
)
_ROMAN_TE = frozenset(
    "ela evaru evariki entha enta kavali kavalsina cheyali cheyyali untundi vastundi vachu "
    "teravachu cheravachu teeskovali tisukovali ento emiti ekkada kosam patralu darakhastu "
    "arhata arhulu".split()
)


def detect_language(text: str) -> str:
    """Return one of: en, hi, te, hinglish, tenglish. A heuristic, good enough for routing."""
    dev = sum(1 for ch in text if "ऀ" <= ch <= "ॿ")
    tel = sum(1 for ch in text if "ఀ" <= ch <= "౿")
    lat = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if max(dev, tel) > 0 and max(dev, tel) * 2 >= lat:
        return "hi" if dev >= tel else "te"
    tokens = set(tokenize(text))
    hi_hits = len(tokens & _ROMAN_HI)
    te_hits = len(tokens & _ROMAN_TE)
    if hi_hits > te_hits:
        return "hinglish"
    if te_hits > hi_hits:
        return "tenglish"
    return "en"
