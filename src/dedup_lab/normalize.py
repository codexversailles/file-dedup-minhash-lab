from __future__ import annotations

import hashlib
import re
import unicodedata

_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACES = re.compile(r"\s+", re.UNICODE)
_ALNUM_TOKEN = re.compile(r"[a-z0-9]+", re.ASCII)
_MID_SENTENCE_PROPER = re.compile(r"(?<=[a-z0-9,;:\-\(\)]\s)([A-Z][a-z]{2,})")


def normalize_text(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    stripped = _NON_WORD.sub("", folded)
    return _SPACES.sub(" ", stripped).strip()


def raw_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_sha256(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def extract_fact_anchors(raw_text: str) -> frozenset[str]:
    nfkc = unicodedata.normalize("NFKC", raw_text)
    numeric_tokens = {
        tok
        for tok in _ALNUM_TOKEN.findall(nfkc.casefold())
        if any(ch.isdigit() for ch in tok)
    }
    proper_tokens = {
        match.group(1).casefold()
        for match in _MID_SENTENCE_PROPER.finditer(nfkc)
    }
    return frozenset(numeric_tokens | proper_tokens)
