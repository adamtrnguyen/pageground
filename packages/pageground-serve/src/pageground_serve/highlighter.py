"""Zero-GPU lexical semantic highlighting and pluggable sentence scoring."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from types import ModuleType

_segmenter: ModuleType | None
try:
    _segmenter = importlib.import_module("syntok.segmenter")
except Exception:  # pragma: no cover - optional dependency
    _segmenter = None

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def split_sentences(text: str) -> list[str]:
    """Split passage text into non-empty sentences (uses `syntok` when installed, regex fallback otherwise)."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if _segmenter is None:
        return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    out: list[str] = []
    for paragraph in _segmenter.process(cleaned):
        out.extend("".join(tok.spacing + tok.value for tok in sentence).strip() for sentence in paragraph)
    return [s for s in out if s]


def best_sentence_from(sentences: list[str], scores: list[float]) -> str | None:
    """Pick the highest-scoring sentence from pre-split `sentences` (first wins ties)."""
    if not sentences:
        return None
    if len(sentences) == 1:
        return sentences[0]
    if len(scores) != len(sentences):
        raise ValueError(f"scores length ({len(scores)}) must match sentences length ({len(sentences)})")
    return sentences[max(range(len(sentences)), key=lambda i: scores[i])]


def best_sentence(query: str, text: str, score_fn: Callable[[str, list[str]], list[float]]) -> str | None:
    """Select the highest-scoring sentence in `text` via caller-provided `score_fn(query, sentences)`."""
    sentences = split_sentences(text)
    if not sentences:
        return None
    if len(sentences) == 1:
        return sentences[0]
    return best_sentence_from(sentences, score_fn(query, sentences))


def content_tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric content tokens, falling back to raw tokens if all are stopwords."""
    raw = _TOKEN_RE.findall(text.lower())
    filtered = {tok for tok in raw if len(tok) > 1 and tok not in _STOPWORDS}
    return filtered or set(raw)


def best_sentence_lexical(query: str, text: str) -> str | None:
    """Zero-GPU CPU highlight picker maximizing query content-term coverage (first wins ties)."""
    sentences = split_sentences(text)
    if not sentences:
        return None
    if len(sentences) == 1:
        return sentences[0]
    q_terms = content_tokens(query)
    if not q_terms:
        return sentences[0]
    scores: list[float] = []
    for sentence in sentences:
        s_terms = content_tokens(sentence)
        overlap = len(q_terms & s_terms)
        scores.append((overlap / len(q_terms)) + (0.1 * overlap / max(1, len(s_terms))))
    return best_sentence_from(sentences, scores)
