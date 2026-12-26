"""Explicit retrieval backend boundary (`RetrievalBackend(ABC)`) + BM25, Parquet, and LanceDB engines."""

from __future__ import annotations

import importlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pageground_core.corpus import BuiltCorpus, load_parquet_corpus
from pageground_core.provenance import tokenize_words
from pageground_core.retrieval import FusionParams, ParquetChunkIndex
from pageground_core.schema import CorpusBundle, DocumentRecord, PageRecord

BackendMode = Literal["auto", "parquet", "lancedb"]


@dataclass(frozen=True)
class SearchHit:
    document_id: str
    corpus: str
    title: str
    pdf_page: int
    score: float
    snippet: str


class RetrievalBackend(ABC):
    """Explicit polymorphism boundary between in-memory BM25 fakes, Parquet indices, and frozen LanceDB snapshots."""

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


class ParquetCorpusBackend(RetrievalBackend):
    """Deterministic inverted-index hybrid/lexical backend over a verified Parquet corpus directory.

    Reads `documents.parquet`, `pages.parquet`, `sections.parquet`, and `chunks.parquet` with zero
    external API keys and zero network access.
    """

    def __init__(
        self,
        built: BuiltCorpus,
        *,
        hybrid: bool = True,
        fusion: FusionParams | None = None,
    ) -> None:
        self._built = built
        self._hybrid = hybrid
        self._fusion = fusion or FusionParams(alpha=0.35, lam=0.5, kappa=60.0)
        self._index = ParquetChunkIndex.from_built_corpus(built, build_dense_proxy=hybrid)

    @classmethod
    def from_corpus_dir(
        cls,
        corpus_dir: Path,
        *,
        verify_manifest: bool = True,
        hybrid: bool = True,
        fusion: FusionParams | None = None,
    ) -> ParquetCorpusBackend:
        built = load_parquet_corpus(corpus_dir, verify_manifest=verify_manifest)
        return cls(built, hybrid=hybrid, fusion=fusion)

    @property
    def corpus(self) -> BuiltCorpus:
        return self._built

    @property
    def index(self) -> ParquetChunkIndex:
        return self._index

    def search(
        self,
        question: str,
        *,
        terms: str = "",
        corpus: str = "",
        document_id: str = "",
        k: int = 5,
    ) -> list[SearchHit]:
        if self._hybrid:
            res = self._index.search_hybrid(
                question,
                terms=terms,
                corpus=corpus,
                document_id=document_id,
                k=k,
                fusion=self._fusion,
            )
            hits = res.ranked_hits
        else:
            hits = tuple(
                self._index.search_lexical(
                    question,
                    terms=terms,
                    corpus=corpus,
                    document_id=document_id,
                    k=k,
                )
            )
        return [
            SearchHit(
                document_id=h.document_id,
                corpus=h.corpus,
                title=h.title,
                pdf_page=h.pdf_page,
                score=round(h.score, 4),
                snippet=h.snippet,
            )
            for h in hits
        ]

    def read_page(self, document_id: str, pdf_page: int) -> str | None:
        return self._index.read_page(document_id, pdf_page)

    def read_toc(self, document_id: str) -> list[dict[str, object]]:
        return self._index.read_toc(document_id)


_FTS_SYNTAX_RE = re.compile(r'[:()"\-/+^~*\\\[\]{}!?]+')
_FTS_BOOL_OPS = frozenset({"AND", "OR", "NOT"})


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sanitize_fts_query(query_text: str) -> str:
    cleaned = _FTS_SYNTAX_RE.sub(" ", query_text)
    tokens = [tok.lower() if tok in _FTS_BOOL_OPS else tok for tok in cleaned.split()]
    return " ".join(tokens)


class LanceDBEnvBackend(RetrievalBackend):
    """Frozen LanceDB snapshot backend implementing `RetrievalBackend(ABC)` for `pageground-env`."""

    def __init__(
        self,
        db_path: Path,
        *,
        chunks_table: str = "chunks",
        pages_table: str = "pages",
        toc_table: str = "toc",
        lancedb_module: Any | None = None,
    ) -> None:
        lancedb = lancedb_module
        if lancedb is None:
            try:
                lancedb = importlib.import_module("lancedb")
            except ImportError as exc:
                raise ImportError(
                    "LanceDBEnvBackend requires the optional `lancedb` extra (`uv sync --extra lancedb`)."
                ) from exc
        self._lancedb = lancedb
        self._db = lancedb.connect(str(db_path))
        self._chunks_table = chunks_table
        self._pages_table = pages_table
        self._toc_table = toc_table

    def _table_names(self) -> set[str]:
        resp = self._db.list_tables()
        tables = getattr(resp, "tables", resp)
        return {str(name) for name in tables if not str(name).startswith("._")}

    def has_text_index(self) -> bool:
        """Return True when the chunks table exists and exposes an FTS index on `text`."""
        if self._chunks_table not in self._table_names():
            return False
        tbl = self._db.open_table(self._chunks_table)
        list_indices = getattr(tbl, "list_indices", None)
        if callable(list_indices):
            return any(
                getattr(idx, "index_type", None) == "FTS" and "text" in list(getattr(idx, "columns", ()))
                for idx in list_indices()
            )
        fts_cols = getattr(tbl, "fts_columns", None)
        if fts_cols is not None:
            return "text" in fts_cols
        return True

    def _resolve_match_query_cls(self) -> Any | None:
        query_mod = getattr(self._lancedb, "query", None)
        match_cls = getattr(query_mod, "MatchQuery", None)
        if match_cls is not None:
            return match_cls
        if getattr(self._lancedb, "__name__", None) == "lancedb":
            try:
                lancedb_query = importlib.import_module("lancedb.query")
            except ImportError:
                return None
            return getattr(lancedb_query, "MatchQuery", None)
        return None

    def _build_fts_query(self, query_text: str) -> object | None:
        sanitized = _sanitize_fts_query(query_text)
        if not sanitized:
            return None
        match_cls = self._resolve_match_query_cls()
        if match_cls is not None:
            return match_cls(query_text, "text")
        return sanitized

    @staticmethod
    def _row_to_hit(row: Mapping[str, object]) -> SearchHit:
        raw_score = row.get("_score", row.get("_relevance_score", 0.0))
        score = float(str(raw_score)) if raw_score is not None else 0.0
        raw_page = row.get("pdf_page", 1)
        pdf_page = int(str(raw_page)) if raw_page is not None else 1
        text = str(row.get("text", ""))
        return SearchHit(
            document_id=str(row.get("document_id", "")),
            corpus=str(row.get("corpus", "docs")),
            title=str(row.get("title", row.get("document_id", ""))),
            pdf_page=pdf_page,
            score=round(score, 4),
            snippet=text[:260],
        )

    def search(
        self,
        question: str,
        *,
        terms: str = "",
        corpus: str = "",
        document_id: str = "",
        k: int = 5,
    ) -> list[SearchHit]:
        query_text = f"{question} {terms}".strip()
        if not query_text or k <= 0 or not self.has_text_index():
            return []
        fts_query = self._build_fts_query(query_text)
        if fts_query is None:
            return []
        tbl = self._db.open_table(self._chunks_table)
        query = tbl.search(fts_query, query_type="fts")
        predicates: list[str] = []
        if corpus:
            predicates.append(f"corpus = {_sql_literal(corpus)}")
        if document_id:
            predicates.append(f"document_id = {_sql_literal(document_id)}")
        if predicates:
            query = query.where(" AND ".join(predicates), prefilter=True)
        rows = query.limit(max(1, k)).to_list()
        return [self._row_to_hit(row) for row in rows[: max(1, k)] if isinstance(row, Mapping)]

    def read_page(self, document_id: str, pdf_page: int) -> str | None:
        if self._pages_table not in self._table_names():
            return None
        tbl = self._db.open_table(self._pages_table)
        where = f"document_id = {_sql_literal(document_id)} AND pdf_page = {int(pdf_page)}"
        rows = tbl.search().where(where).limit(1).to_list()
        if not rows:
            return None
        return str(rows[0].get("text", ""))

    def read_toc(self, document_id: str) -> list[dict[str, object]]:
        if self._toc_table not in self._table_names():
            return []
        tbl = self._db.open_table(self._toc_table)
        where = f"document_id = {_sql_literal(document_id)}"
        rows = tbl.search().where(where).limit(2000).to_list()
        out: list[dict[str, object]] = [
            {
                "title": str(r.get("title", "")),
                "pdf_page": int(str(r.get("pdf_page", 1))),
                "printed_page": str(r["printed_page"]) if r.get("printed_page") not in (None, "") else None,
                "level": int(str(r.get("level", 1))),
            }
            for r in rows
        ]
        out.sort(key=lambda e: (int(str(e["pdf_page"])), int(str(e["level"])), str(e["title"])))
        return out


def open_corpus_backend(
    corpus_dir: Path,
    *,
    mode: BackendMode = "auto",
    verify_manifest: bool = True,
    hybrid: bool = True,
    built: BuiltCorpus | None = None,
    lancedb_module: Any | None = None,
) -> RetrievalBackend:
    """Open a deterministic retrieval backend over a built corpus directory (`Parquet` or optional `LanceDB`)."""
    lance_dir = corpus_dir / "index.lance"
    if mode == "lancedb":
        if not lance_dir.exists():
            raise FileNotFoundError(f"missing LanceDB snapshot directory: {lance_dir}")
        return LanceDBEnvBackend(lance_dir, lancedb_module=lancedb_module)

    if mode == "auto" and lance_dir.exists():
        if lancedb_module is not None:
            return LanceDBEnvBackend(lance_dir, lancedb_module=lancedb_module)
        try:
            mod = importlib.import_module("lancedb")
        except ImportError:
            mod = None
        if mod is not None:
            return LanceDBEnvBackend(lance_dir, lancedb_module=mod)

    if built is not None:
        return ParquetCorpusBackend(built, hybrid=hybrid)
    return ParquetCorpusBackend.from_corpus_dir(corpus_dir, verify_manifest=verify_manifest, hybrid=hybrid)
