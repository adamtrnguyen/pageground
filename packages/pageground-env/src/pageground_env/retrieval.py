"""Explicit retrieval backend boundary (`RetrievalBackend(ABC)`) + Okapi BM25 memory engine."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from pageground_core.provenance import tokenize_words
from pageground_core.schema import CorpusBundle, DocumentRecord, PageRecord


@dataclass(frozen=True)
class SearchHit:
    document_id: str
    corpus: str
    title: str
    pdf_page: int
    score: float
    snippet: str


class RetrievalBackend(ABC):
    """Explicit polymorphism boundary between in-memory BM25 fakes and frozen LanceDB snapshots."""

    @abstractmethod
    def search(
        self,
        question: str,
        *,
        terms: str = "",
        corpus: str = "",
        document_id: str = "",
        k: int = 5,
    ) -> list[SearchHit]: ...

    @abstractmethod
    def read_page(self, document_id: str, pdf_page: int) -> str | None: ...

    @abstractmethod
    def read_toc(self, document_id: str) -> list[dict[str, object]]: ...


@dataclass(frozen=True)
class _IndexedPage:
    document_id: str
    corpus: str
    title: str
    pdf_page: int
    text: str
    tf: Counter[str]
    length: int


class BM25MemoryBackend(RetrievalBackend):
    """Deterministic Okapi BM25-IDF backend over verbatim pages (zero network, CPU-fast)."""

    def __init__(
        self,
        documents: Sequence[DocumentRecord],
        pages: Sequence[PageRecord],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._docs: dict[str, DocumentRecord] = {d.document_id: d for d in documents}
        self._pages_by_key: dict[tuple[str, int], PageRecord] = {(p.document_id, p.pdf_page): p for p in pages}
        self._entries: list[_IndexedPage] = []
        self._df: Counter[str] = Counter()

        for page in pages:
            doc = self._docs.get(page.document_id)
            title = doc.title if doc else page.document_id
            corpus = doc.corpus if doc else "docs"
            tokens = tokenize_words(f"{title} {page.text}")
            tf = Counter(tokens)
            for tok in tf:
                self._df[tok] += 1
            self._entries.append(
                _IndexedPage(
                    document_id=page.document_id,
                    corpus=corpus,
                    title=title,
                    pdf_page=page.pdf_page,
                    text=page.text,
                    tf=tf,
                    length=len(tokens),
                )
            )
        self._avgdl = (sum(e.length for e in self._entries) / len(self._entries)) if self._entries else 1.0

    @classmethod
    def from_bundle(cls, bundle: CorpusBundle) -> BM25MemoryBackend:
        return cls(bundle.documents, bundle.pages)

    def _bm25(self, q_tokens: Sequence[str], entry: _IndexedPage) -> float:
        n_docs = max(1, len(self._entries))
        score = 0.0
        for tok in q_tokens:
            freq = entry.tf.get(tok, 0)
            if freq == 0:
                continue
            df = self._df.get(tok, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + self._k1 * (1.0 - self._b + self._b * (entry.length / self._avgdl))
            score += idf * (freq * (self._k1 + 1.0) / denom)
        return score

    def search(
        self,
        question: str,
        *,
        terms: str = "",
        corpus: str = "",
        document_id: str = "",
        k: int = 5,
    ) -> list[SearchHit]:
        q_tokens = tokenize_words(f"{question} {terms}")
        if not q_tokens:
            return []
        scored: list[tuple[float, _IndexedPage]] = []
        for entry in self._entries:
            if corpus and entry.corpus != corpus:
                continue
            if document_id and entry.document_id != document_id:
                continue
            s = self._bm25(q_tokens, entry)
            if s > 0.0:
                scored.append((s, entry))
        scored.sort(key=lambda pair: (-pair[0], pair[1].document_id, pair[1].pdf_page))
        return [
            SearchHit(
                document_id=e.document_id,
                corpus=e.corpus,
                title=e.title,
                pdf_page=e.pdf_page,
                score=round(s, 4),
                snippet=e.text[:260],
            )
            for s, e in scored[: max(1, k)]
        ]

    def read_page(self, document_id: str, pdf_page: int) -> str | None:
        pg = self._pages_by_key.get((document_id, pdf_page))
        return pg.text if pg is not None else None

    def read_toc(self, document_id: str) -> list[dict[str, object]]:
        doc = self._docs.get(document_id)
        if doc is None or not doc.has_toc:
            return []
        doc_pages = sorted(
            (p for p in self._pages_by_key.values() if p.document_id == document_id),
            key=lambda p: p.pdf_page,
        )
        return [{"pdf_page": p.pdf_page, "printed_page": p.printed_page, "preview": p.text[:80]} for p in doc_pages]
