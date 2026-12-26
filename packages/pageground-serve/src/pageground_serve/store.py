"""Explicit `abc.ABC` storage/model interfaces, in-memory store, and optional LanceDB backend."""

from __future__ import annotations

import importlib
import math
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from pageground_core.abstention import (
    AbstentionEnvelope,
    MondrianAbstentionGate,
    extract_qpp_features,
)
from pageground_core.provenance import tokenize_words
from pageground_core.retrieval import FusedCandidate, FusionParams, convex_rank_score_fusion
from pageground_core.schema import CorpusBundle, DocumentRecord, PageRecord
from pageground_serve.highlighter import best_sentence_lexical


@dataclass(frozen=True)
class EmbeddingSpace:
    """Descriptor for an embedding model's vector geometry."""

    model_id: str
    dim: int
    normalize: bool = True

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be blank")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "dim": self.dim,
            "normalize": self.normalize,
        }


@dataclass(frozen=True)
class PassageRecord:
    """One retrieved passage with explicit page provenance."""

    chunk_id: str
    document_id: str
    title: str
    corpus: str
    pdf_page: int
    text: str
    score: float
    printed_page: str | None = None
    highlight: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "title": self.title,
            "corpus": self.corpus,
            "pdf_page": self.pdf_page,
            "printed_page": self.printed_page,
            "text": self.text,
            "score": self.score,
            "highlight": self.highlight,
        }


@dataclass(frozen=True)
class PageContent:
    """Verbatim page content returned by `read_page`."""

    document_id: str
    corpus: str
    title: str
    pdf_page: int
    text: str
    printed_page: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "document_id": self.document_id,
            "corpus": self.corpus,
            "title": self.title,
            "pdf_page": self.pdf_page,
            "printed_page": self.printed_page,
            "text": self.text,
        }


@dataclass(frozen=True)
class TocEntry:
    """Table-of-contents outline entry."""

    title: str
    pdf_page: int
    printed_page: str | None = None
    level: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "pdf_page": self.pdf_page,
            "printed_page": self.printed_page,
            "level": self.level,
        }


@dataclass(frozen=True)
class SearchResponse:
    """Hybrid retrieval result paired with its calibrated abstention envelope."""

    corpus: str
    retrieval_mode: str
    hits: tuple[PassageRecord, ...]
    abstention: AbstentionEnvelope

    def to_dict(self) -> dict[str, object]:
        return {
            "corpus": self.corpus,
            "retrieval_mode": self.retrieval_mode,
            "hits": [h.to_dict() for h in self.hits],
            "abstention": self.abstention.to_dict(),
        }


class Embedder(ABC):
    """Explicit polymorphism boundary for query/document text embedders."""

    @abstractmethod
    def space(self) -> EmbeddingSpace: ...

    @abstractmethod
    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]: ...


class Reranker(ABC):
    """Explicit polymorphism boundary for cross-encoder passage rerankers."""

    @abstractmethod
    def model_id(self) -> str: ...

    @abstractmethod
    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


class CorpusStore(ABC):
    """Explicit polymorphism boundary for dense, lexical, and verbatim-page corpus storage."""

    @abstractmethod
    def corpus_name(self) -> str: ...

    @abstractmethod
    def dense_search(
        self,
        query_vector: Sequence[float],
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]: ...

    @abstractmethod
    def lexical_search(
        self,
        query_text: str,
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]: ...

    @abstractmethod
    def read_page(self, document_id: str, pdf_page: int) -> PageContent | None: ...

    @abstractmethod
    def read_toc(self, document_id: str) -> list[TocEntry]: ...

    @abstractmethod
    def has_text_index(self) -> bool: ...


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@dataclass(frozen=True)
class _StoredChunk:
    record: PassageRecord
    vector: tuple[float, ...]
    tf: Counter[str]
    length: int


class InMemoryCorpusStore(CorpusStore):
    """Zero-dependency in-memory hybrid store (cosine dense + Okapi BM25 lexical) for offline tests and demos."""

    def __init__(
        self,
        corpus: str,
        documents: Sequence[DocumentRecord],
        pages: Sequence[PageRecord],
        *,
        vectors_by_chunk: Mapping[str, Sequence[float]] | None = None,
        embedder: Embedder | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._corpus = corpus
        self._k1 = k1
        self._b = b
        self._docs: dict[str, DocumentRecord] = {d.document_id: d for d in documents}
        self._pages, raw_records = self._build_pages_and_records(corpus, pages)
        computed_vecs = self._resolve_vectors(raw_records, vectors_by_chunk, embedder)
        self._df: Counter[str] = Counter()
        self._chunks = self._index_records(raw_records, computed_vecs)
        self._avgdl = (sum(c.length for c in self._chunks) / len(self._chunks)) if self._chunks else 1.0

    def _build_pages_and_records(
        self,
        corpus: str,
        pages: Sequence[PageRecord],
    ) -> tuple[dict[tuple[str, int], PageContent], list[PassageRecord]]:
        page_map: dict[tuple[str, int], PageContent] = {}
        raw_records: list[PassageRecord] = []
        for page in pages:
            doc = self._docs.get(page.document_id)
            title = doc.title if doc is not None else page.document_id
            page_map[(page.document_id, page.pdf_page)] = PageContent(
                document_id=page.document_id,
                corpus=corpus,
                title=title,
                pdf_page=page.pdf_page,
                printed_page=page.printed_page,
                text=page.text,
            )
            raw_records.append(
                PassageRecord(
                    chunk_id=f"{page.document_id}:p{page.pdf_page}",
                    document_id=page.document_id,
                    title=title,
                    corpus=corpus,
                    pdf_page=page.pdf_page,
                    printed_page=page.printed_page,
                    text=page.text,
                    score=0.0,
                )
            )
        return page_map, raw_records

    @staticmethod
    def _resolve_vectors(
        raw_records: Sequence[PassageRecord],
        vectors_by_chunk: Mapping[str, Sequence[float]] | None,
        embedder: Embedder | None,
    ) -> dict[str, tuple[float, ...]]:
        if vectors_by_chunk is not None:
            return {cid: tuple(float(x) for x in vec) for cid, vec in vectors_by_chunk.items()}
        if embedder is not None and raw_records:
            vecs = embedder.encode([r.text for r in raw_records], is_query=False)
            return {rec.chunk_id: tuple(float(x) for x in vec) for rec, vec in zip(raw_records, vecs, strict=True)}
        return {}

    def _index_records(
        self,
        raw_records: Sequence[PassageRecord],
        computed_vecs: Mapping[str, tuple[float, ...]],
    ) -> list[_StoredChunk]:
        chunks: list[_StoredChunk] = []
        for rec in raw_records:
            tokens = tokenize_words(f"{rec.title} {rec.text}")
            tf = Counter(tokens)
            for tok in tf:
                self._df[tok] += 1
            chunks.append(
                _StoredChunk(
                    record=rec,
                    vector=computed_vecs.get(rec.chunk_id, ()),
                    tf=tf,
                    length=len(tokens),
                )
            )
        return chunks

    @classmethod
    def from_bundle(
        cls,
        bundle: CorpusBundle,
        *,
        corpus: str = "default",
        embedder: Embedder | None = None,
    ) -> InMemoryCorpusStore:
        return cls(corpus, bundle.documents, bundle.pages, embedder=embedder)

    def corpus_name(self) -> str:
        return self._corpus

    def has_text_index(self) -> bool:
        return True

    def dense_search(
        self,
        query_vector: Sequence[float],
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]:
        if k <= 0:
            return []
        scored: list[tuple[float, PassageRecord]] = []
        for entry in self._chunks:
            if document_id and entry.record.document_id != document_id:
                continue
            if not entry.vector:
                continue
            sim = _cosine(query_vector, entry.vector)
            scored.append((sim, entry.record))
        scored.sort(key=lambda pair: (-pair[0], pair[1].document_id, pair[1].pdf_page))
        return [
            PassageRecord(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                title=r.title,
                corpus=r.corpus,
                pdf_page=r.pdf_page,
                printed_page=r.printed_page,
                text=r.text,
                score=round(s, 6),
            )
            for s, r in scored[:k]
        ]

    def lexical_search(
        self,
        query_text: str,
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]:
        if k <= 0:
            return []
        q_tokens = tokenize_words(query_text)
        if not q_tokens:
            return []
        n_docs = max(1, len(self._chunks))
        scored: list[tuple[float, PassageRecord]] = []
        for entry in self._chunks:
            if document_id and entry.record.document_id != document_id:
                continue
            bm25 = 0.0
            for tok in q_tokens:
                freq = entry.tf.get(tok, 0)
                if freq == 0:
                    continue
                df = self._df.get(tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self._k1 * (1.0 - self._b + self._b * (entry.length / self._avgdl))
                bm25 += idf * (freq * (self._k1 + 1.0) / denom)
            if bm25 > 0.0:
                scored.append((bm25, entry.record))
        scored.sort(key=lambda pair: (-pair[0], pair[1].document_id, pair[1].pdf_page))
        return [
            PassageRecord(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                title=r.title,
                corpus=r.corpus,
                pdf_page=r.pdf_page,
                printed_page=r.printed_page,
                text=r.text,
                score=round(s, 6),
            )
            for s, r in scored[:k]
        ]

    def read_page(self, document_id: str, pdf_page: int) -> PageContent | None:
        return self._pages.get((document_id, pdf_page))

    def read_toc(self, document_id: str) -> list[TocEntry]:
        doc = self._docs.get(document_id)
        if doc is None or not doc.has_toc:
            return []
        pages = sorted(
            (p for (did, _), p in self._pages.items() if did == document_id),
            key=lambda p: p.pdf_page,
        )
        return [
            TocEntry(
                title=p.text[:80].strip() or f"Page {p.pdf_page}",
                pdf_page=p.pdf_page,
                printed_page=p.printed_page,
            )
            for p in pages
        ]


class LanceDBStore(CorpusStore):
    """Optional-extra LanceDB corpus store supporting dense ANN/exact search, BM25 FTS, and verbatim pages."""

    def __init__(
        self,
        corpus: str,
        db_path: str,
        *,
        vector_table: str = "chunks",
        pages_table: str = "pages",
        toc_table: str = "toc",
        nprobes: int = 0,
        distance_metric: str = "cosine",
        id_column: str = "document_id",
        title_column: str = "title",
        page_column: str = "pdf_page",
        lancedb_module: Any | None = None,
    ) -> None:
        lancedb = lancedb_module
        if lancedb is None:
            try:
                lancedb = importlib.import_module("lancedb")
            except ImportError as exc:
                raise ImportError(
                    "LanceDBStore requires the optional `lancedb` extra (`uv sync --extra lancedb`)."
                ) from exc
        self._lancedb = lancedb
        self._corpus = corpus
        self._db = lancedb.connect(db_path)
        self._vector_table = vector_table
        self._pages_table = pages_table
        self._toc_table = toc_table
        self._nprobes = max(0, nprobes)
        self._distance_metric = distance_metric
        self._id_column = id_column
        self._title_column = title_column
        self._page_column = page_column

    def corpus_name(self) -> str:
        return self._corpus

    def _table_names(self) -> set[str]:
        resp = self._db.list_tables()
        tables = getattr(resp, "tables", resp)
        return {str(name) for name in tables if not str(name).startswith("._")}

    def has_text_index(self) -> bool:
        if self._vector_table not in self._table_names():
            return False
        tbl = self._db.open_table(self._vector_table)
        return any(idx.index_type == "FTS" and list(idx.columns) == ["text"] for idx in tbl.list_indices())

    def _distance_to_score(self, dist: float) -> float:
        if self._distance_metric.strip().lower() == "l2":
            return 1.0 / (1.0 + max(0.0, dist))
        return 1.0 - dist

    def _row_to_passage(self, row: Mapping[str, object]) -> PassageRecord:
        if "_relevance_score" in row:
            score = float(str(row["_relevance_score"]))
        elif "_distance" in row:
            score = self._distance_to_score(float(str(row["_distance"])))
        elif "_score" in row:
            score = float(str(row["_score"]))
        else:
            score = 0.0
        raw_page = row.get(self._page_column, 0)
        pdf_page = int(str(raw_page)) if raw_page is not None else 0
        raw_printed = row.get("printed_page")
        printed = str(raw_printed) if raw_printed not in (None, "") else None
        return PassageRecord(
            chunk_id=str(row.get("chunk_id", "")),
            document_id=str(row.get(self._id_column, "")),
            title=str(row.get(self._title_column, "")),
            corpus=self._corpus,
            pdf_page=pdf_page,
            printed_page=printed,
            text=str(row.get("text", "")),
            score=round(score, 6),
        )

    def dense_search(
        self,
        query_vector: Sequence[float],
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]:
        if k <= 0:
            return []
        tbl = self._db.open_table(self._vector_table)
        query = tbl.search(list(query_vector))
        query.distance_type(self._distance_metric)
        where = f"{self._id_column} = {_sql_literal(document_id)}" if document_id else None
        # Filtered searches bypass IVF probes so exact recall is preserved under selective filters.
        query = query.nprobes(self._nprobes) if self._nprobes > 0 and where is None else query.bypass_vector_index()
        if where is not None:
            query = query.where(where, prefilter=True)
        cols = [name for name in tbl.schema.names if name != "vector"] + ["_distance"]
        rows = query.select(cols).limit(k).to_list()
        return [self._row_to_passage(row) for row in rows[:k]]

    def _resolve_match_query_cls(self) -> Any:
        query_mod = getattr(self._lancedb, "query", None)
        match_cls = getattr(query_mod, "MatchQuery", None)
        if match_cls is not None:
            return match_cls
        lancedb_query = importlib.import_module("lancedb.query")
        return lancedb_query.MatchQuery

    def lexical_search(
        self,
        query_text: str,
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]:
        if k <= 0 or not query_text.strip() or not self.has_text_index():
            return []
        match_query = self._resolve_match_query_cls()
        tbl = self._db.open_table(self._vector_table)
        query = tbl.search(match_query(query_text, "text"), query_type="fts")
        if document_id:
            query = query.where(f"{self._id_column} = {_sql_literal(document_id)}", prefilter=True)
        cols = [name for name in tbl.schema.names if name != "vector"] + ["_score"]
        rows = query.select(cols).limit(k).to_list()
        return [self._row_to_passage(row) for row in rows[:k]]

    def read_page(self, document_id: str, pdf_page: int) -> PageContent | None:
        if self._pages_table not in self._table_names():
            return None
        tbl = self._db.open_table(self._pages_table)
        where = f"{self._id_column} = {_sql_literal(document_id)} AND {self._page_column} = {int(pdf_page)}"
        rows = tbl.search().where(where).limit(1).to_list()
        if not rows:
            return None
        row = rows[0]
        raw_printed = row.get("printed_page")
        return PageContent(
            document_id=document_id,
            corpus=self._corpus,
            title=str(row.get(self._title_column, document_id)),
            pdf_page=int(pdf_page),
            printed_page=str(raw_printed) if raw_printed not in (None, "") else None,
            text=str(row.get("text", "")),
        )

    def read_toc(self, document_id: str) -> list[TocEntry]:
        if self._toc_table not in self._table_names():
            return []
        tbl = self._db.open_table(self._toc_table)
        where = f"{self._id_column} = {_sql_literal(document_id)}"
        rows = tbl.search().where(where).limit(2000).to_list()
        entries = [
            TocEntry(
                title=str(row.get("title", "")),
                pdf_page=int(row.get(self._page_column, 0)),
                printed_page=str(row["printed_page"]) if row.get("printed_page") not in (None, "") else None,
                level=int(row.get("level", 1)),
            )
            for row in rows
        ]
        entries.sort(key=lambda e: (e.pdf_page, e.level, e.title))
        return entries


@dataclass
class LanceDBBackend:
    """High-level hybrid retrieval backend wiring store, embedder, reranker, fusion, highlighting, and abstention."""

    store: CorpusStore
    embedder: Embedder
    reranker: Reranker | None = None
    fusion: FusionParams = field(default_factory=FusionParams)
    fetch_k: int = 20
    abstention_gate: MondrianAbstentionGate = field(default_factory=MondrianAbstentionGate)
    model_lock: threading.Lock | None = None

    def _model_section(self, lock: threading.Lock | None) -> AbstractContextManager[object]:
        active = lock if lock is not None else self.model_lock
        return active if active is not None else nullcontext()

    def _empty_response(
        self,
        corpus: str,
        cleaned_q: str,
        cleaned_terms: str,
        retrieval_mode: str,
    ) -> SearchResponse:
        qpp = extract_qpp_features(cleaned_q, terms=cleaned_terms)
        env = self.abstention_gate.evaluate(corpus, qpp, query=cleaned_q, has_hits=False)
        return SearchResponse(corpus=corpus, retrieval_mode=retrieval_mode, hits=(), abstention=env)

    def _order_candidates(
        self,
        cleaned_q: str,
        fused: Sequence[FusedCandidate[PassageRecord]],
        *,
        rerank: bool,
        model_lock: threading.Lock | None = None,
    ) -> tuple[list[tuple[PassageRecord, float]], list[float]]:
        if rerank and self.reranker is not None:
            pairs = [(cleaned_q, cand.item.text) for cand in fused]
            with self._model_section(model_lock):
                rerank_scores = self.reranker.score_pairs(pairs)
            paired = sorted(zip(fused, rerank_scores, strict=True), key=lambda pair: -pair[1])
            return [(cand.item, float(score)) for cand, score in paired], rerank_scores
        return [(cand.item, cand.fused_score) for cand in fused], []

    @staticmethod
    def _highlight_hits(
        ordered_items: Sequence[tuple[PassageRecord, float]],
        *,
        k: int,
        highlight_query: str,
    ) -> list[PassageRecord]:
        return [
            PassageRecord(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                title=item.title,
                corpus=item.corpus,
                pdf_page=item.pdf_page,
                printed_page=item.printed_page,
                text=item.text,
                score=round(score, 6),
                highlight=best_sentence_lexical(highlight_query, item.text),
            )
            for item, score in ordered_items[:k]
        ]

    def search(
        self,
        question: str,
        *,
        terms: str = "",
        document_id: str | None = None,
        k: int = 5,
        rerank: bool = True,
        model_lock: threading.Lock | None = None,
    ) -> SearchResponse:
        """Run hybrid dense + lexical search, convex fusion, optional rerank, lexical highlight, and abstention.

        Acquires `model_lock` (or `self.model_lock`) strictly around model inference (`embedder.encode`
        and `reranker.score_pairs`), releasing it during store I/O, fusion, highlighting, and abstention.
        """
        cleaned_q = question.strip()
        cleaned_terms = terms.strip()
        corpus = self.store.corpus_name()
        if not cleaned_q or k <= 0:
            return self._empty_response(corpus, cleaned_q, cleaned_terms, "empty")

        pool_k = max(k, self.fetch_k)
        with self._model_section(model_lock):
            q_vec = self.embedder.encode([cleaned_q], is_query=True)[0]
        dense_hits = self.store.dense_search(q_vec, k=pool_k, document_id=document_id)

        lexical_query = f"{cleaned_q} {cleaned_terms}".strip()
        has_fts = self.store.has_text_index()
        lexical_hits = self.store.lexical_search(lexical_query, k=pool_k, document_id=document_id) if has_fts else []
        retrieval_mode = "hybrid" if has_fts else "dense-only (no FTS index)"

        fused = convex_rank_score_fusion(
            [(hit, hit.score) for hit in dense_hits],
            [(hit, hit.score) for hit in lexical_hits],
            key=lambda hit: hit.chunk_id,
            limit=pool_k,
            params=self.fusion,
        )
        if not fused:
            return self._empty_response(corpus, cleaned_q, cleaned_terms, retrieval_mode)

        ordered_items, rerank_scores = self._order_candidates(
            cleaned_q,
            fused,
            rerank=rerank,
            model_lock=model_lock,
        )
        top_hits = self._highlight_hits(ordered_items, k=k, highlight_query=lexical_query)
        lead = top_hits[0]
        qpp = extract_qpp_features(
            cleaned_q,
            terms=cleaned_terms,
            dense_scores=[h.score for h in dense_hits],
            lexical_scores=[h.score for h in lexical_hits],
            fused_scores=[c.fused_score for c in fused],
            rerank_scores=rerank_scores,
            dense_ids=[h.chunk_id for h in dense_hits],
            lexical_ids=[h.chunk_id for h in lexical_hits],
            top1_id=lead.chunk_id,
            top1_text=lead.text,
        )
        envelope = self.abstention_gate.evaluate(
            corpus,
            qpp,
            query=cleaned_q,
            candidate_texts=[h.text for h in top_hits],
            has_hits=True,
        )
        return SearchResponse(
            corpus=corpus,
            retrieval_mode=retrieval_mode,
            hits=tuple(top_hits),
            abstention=envelope,
        )

    def read_page(self, document_id: str, pdf_page: int) -> PageContent | None:
        return self.store.read_page(document_id, pdf_page)

    def read_toc(self, document_id: str) -> list[TocEntry]:
        return self.store.read_toc(document_id)
