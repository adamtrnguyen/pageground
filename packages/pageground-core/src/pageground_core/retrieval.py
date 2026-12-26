"""Deterministic rank-score fusion and fast inverted-index hybrid retrieval over built Parquet corpora."""

from __future__ import annotations

import heapq
import math
import zlib
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from itertools import starmap
from typing import Any, Final, Generic, TypeVar

from pageground_core.abstention import content_tokens_from_words
from pageground_core.corpus import BuiltCorpus, resolve_section_page
from pageground_core.provenance import tokenize_words
from pageground_core.schema import ChunkRecord, DocumentRecord, PageRecord, SectionRecord

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional accelerator
    _np = None

T = TypeVar("T")

RRF_K: Final[int] = 60
_SUBWORD_BUCKETS: Final[int] = 4096
_EMPTY_U32: Final[array[int]] = array("I")
_EMPTY_F64: Final[array[float]] = array("d")


@dataclass(frozen=True)
class FusionParams:
    """Per-corpus convex rank-score fusion parameters `(alpha, lam, kappa)`.

    - `alpha` in `[0, 1]`: weight on the dense channel (`1 - alpha` on the lexical channel).
    - `lam` in `[0, 1]`: weight on min-max normalized raw channel score (`1 - lam` on reciprocal rank).
    - `kappa > 0`: reciprocal-rank smoothing constant (60.0 matches standard RRF).
    """

    alpha: float = 0.5
    lam: float = 0.5
    kappa: float = 60.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if not 0.0 <= self.lam <= 1.0:
            raise ValueError(f"lam must be in [0, 1], got {self.lam}")
        if self.kappa <= 0.0:
            raise ValueError(f"kappa must be > 0, got {self.kappa}")


@dataclass(frozen=True)
class FusedCandidate(Generic[T]):
    """One fused retrieval candidate retaining per-channel ranks and raw scores for QPP."""

    item: T
    fused_score: float
    dense_rank: int | None
    lexical_rank: int | None
    dense_score: float | None
    lexical_score: float | None


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]],
    key: Callable[[T], Hashable],
    limit: int,
    k: int = RRF_K,
) -> list[tuple[T, float]]:
    """Return top `limit` `(item, score)` pairs using 0-based `1 / (k + rank)` RRF."""
    if limit <= 0:
        return []
    if k <= 0:
        raise ValueError(f"RRF k must be > 0, got {k}")
    scores: dict[Hashable, float] = {}
    items: dict[Hashable, T] = {}
    for ranking in rankings:
        seen: set[Hashable] = set()
        for rank, item in enumerate(ranking):
            ident = key(item)
            if ident in seen:
                continue
            seen.add(ident)
            items.setdefault(ident, item)
            scores[ident] = scores.get(ident, 0.0) + 1.0 / (k + rank)
    order = sorted(scores, key=lambda ident: -scores[ident])
    return [(items[ident], scores[ident]) for ident in order[:limit]]


def _min_max_normalize(raw_scores: dict[Hashable, float]) -> dict[Hashable, float]:
    if not raw_scores:
        return {}
    vals = list(raw_scores.values())
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {ident: (1.0 if score > 0.0 else 0.0) for ident, score in raw_scores.items()}
    return {ident: (score - lo) / span for ident, score in raw_scores.items()}


def _dedupe_channel(
    ranked: Sequence[tuple[T, float]],
    key: Callable[[T], Hashable],
) -> tuple[dict[Hashable, T], dict[Hashable, int], dict[Hashable, float]]:
    items: dict[Hashable, T] = {}
    ranks: dict[Hashable, int] = {}
    scores: dict[Hashable, float] = {}
    pos = 0
    for item, raw_score in ranked:
        ident = key(item)
        if ident in ranks:
            continue
        items[ident] = item
        ranks[ident] = pos
        scores[ident] = float(raw_score)
        pos += 1
    return items, ranks, scores


def convex_rank_score_fusion(
    dense_ranked: Sequence[tuple[T, float]],
    lexical_ranked: Sequence[tuple[T, float]],
    key: Callable[[T], Hashable],
    limit: int,
    params: FusionParams | None = None,
) -> list[FusedCandidate[T]]:
    """Fuse dense and lexical channels via convex rank-score combination `(alpha, lam, kappa)`.

    For each channel `c`, a candidate at 0-based rank `r` with min-max normalized score `s_norm`
    receives channel score `lam * s_norm + (1 - lam) * (kappa / (kappa + r))` (or `0.0` if absent).
    The fused score is `alpha * dense_channel + (1 - alpha) * lexical_channel`.
    Setting `lam = 0.0` and `alpha = 0.5` recovers uniform RRF up to the constant factor `kappa / 2`.
    """
    if limit <= 0:
        return []
    cfg = FusionParams() if params is None else params
    d_items, d_ranks, d_raw = _dedupe_channel(dense_ranked, key)
    l_items, l_ranks, l_raw = _dedupe_channel(lexical_ranked, key)

    d_norm = _min_max_normalize(d_raw)
    l_norm = _min_max_normalize(l_raw)

    ordered_keys: list[Hashable] = list(d_items)
    ordered_keys.extend(ident for ident in l_items if ident not in d_items)

    fused: list[FusedCandidate[T]] = []
    for ident in ordered_keys:
        d_rank = d_ranks.get(ident)
        l_rank = l_ranks.get(ident)
        d_channel = (
            cfg.lam * d_norm[ident] + (1.0 - cfg.lam) * (cfg.kappa / (cfg.kappa + d_rank))
            if d_rank is not None
            else 0.0
        )
        l_channel = (
            cfg.lam * l_norm[ident] + (1.0 - cfg.lam) * (cfg.kappa / (cfg.kappa + l_rank))
            if l_rank is not None
            else 0.0
        )
        score = cfg.alpha * d_channel + (1.0 - cfg.alpha) * l_channel
        item = d_items[ident] if ident in d_items else l_items[ident]
        fused.append(
            FusedCandidate(
                item=item,
                fused_score=round(score, 6),
                dense_rank=d_rank,
                lexical_rank=l_rank,
                dense_score=d_raw.get(ident),
                lexical_score=l_raw.get(ident),
            )
        )

    fused.sort(key=lambda c: -c.fused_score)
    return fused[:limit]


@dataclass(frozen=True)
class ChunkSearchHit:
    """One retrieved chunk/page hit with exact provenance coordinates."""

    chunk_id: str
    document_id: str
    corpus: str
    title: str
    pdf_page: int
    score: float
    text: str
    snippet: str
    printed_page: str | None = None
    anchor: str | None = None


@dataclass(frozen=True)
class MultiChannelRetrieval:
    """Complete per-query multi-channel trace (`lexical`, `dense_proxy`, `fused`, `rerank`) for QPP & serving."""

    query: str
    terms: str
    corpus: str
    lexical_hits: tuple[ChunkSearchHit, ...]
    dense_hits: tuple[ChunkSearchHit, ...]
    fused_hits: tuple[FusedCandidate[ChunkSearchHit], ...]
    rerank_scores: tuple[float, ...]
    ranked_hits: tuple[ChunkSearchHit, ...]


@dataclass(frozen=True)
class _ChunkMeta:
    chunk_id: str
    document_id: str
    corpus: str
    title: str
    pdf_page: int
    printed_page: str | None
    anchor: str | None
    text: str
    length: int


def _token_subword_buckets(tok: str) -> tuple[tuple[int, int], ...]:
    counts: dict[int, int] = {}
    stem = tok[:5] if len(tok) > 5 else tok
    sb = zlib.crc32(f"s:{stem}".encode()) % _SUBWORD_BUCKETS
    counts[sb] = 2
    if len(tok) >= 4:
        padded = f"^{tok}$"
        for i in range(len(padded) - 3):
            gb = zlib.crc32(padded[i : i + 4].encode()) % _SUBWORD_BUCKETS
            counts[gb] = counts.get(gb, 0) + 1
    return tuple(sorted(counts.items()))


def _subword_features_from_words(
    words: Sequence[str],
    vocab_memo: dict[str, tuple[tuple[int, int], ...]] | None = None,
) -> dict[int, int]:
    """Extract deterministic hashed character-4gram + word-prefix features from pre-tokenized words."""
    counts: dict[int, int] = {}
    for tok in sorted(content_tokens_from_words(words)):
        if vocab_memo is not None:
            pairs = vocab_memo.get(tok)
            if pairs is None:
                pairs = _token_subword_buckets(tok)
                vocab_memo[tok] = pairs
        else:
            pairs = _token_subword_buckets(tok)
        for bucket, delta in pairs:
            counts[bucket] = counts.get(bucket, 0) + delta
    return counts


def _subword_features(text: str) -> dict[int, int]:
    """Extract deterministic hashed character-4gram + word-prefix features for zero-GPU semantic-neighborhood proxy."""
    return _subword_features_from_words(tokenize_words(text))


class ParquetChunkIndex:
    """Zero-API-key inverted-index BM25 + subword-cosine hybrid engine over a `BuiltCorpus`.

    Built once over `documents.parquet`, `pages.parquet`, `sections.parquet`, and `chunks.parquet`
    (`4,206` pages / `10,893` chunks) for millisecond local retrieval without external model services.
    """

    def __init__(
        self,
        documents: Sequence[DocumentRecord],
        pages: Sequence[PageRecord],
        sections: Sequence[SectionRecord],
        chunks: Sequence[ChunkRecord],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        build_dense_proxy: bool = True,
        use_numpy: bool | None = None,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._use_numpy = (_np is not None) if use_numpy is None else (bool(use_numpy) and _np is not None)
        self._docs: dict[str, DocumentRecord] = {d.document_id: d for d in documents}
        self._pages: dict[tuple[str, int], PageRecord] = {(p.document_id, p.pdf_page): p for p in pages}
        self._toc_by_doc = self._build_toc_map(pages, sections)

        effective_chunks = list(chunks) if chunks else self._chunks_from_pages(pages)
        self._metas: list[_ChunkMeta] = []
        self._corpus_chunk_ids: dict[str, array[int]] = {}
        self._doc_chunk_ids: dict[str, array[int]] = {}
        self._corpus_chunk_ids_np: dict[str, Any] = {}
        self._doc_chunk_ids_np: dict[str, Any] = {}
        self._lex_df: dict[str, int] = {}
        self._lex_ids: dict[str, array[int]] = {}
        self._lex_wts: dict[str, array[float]] = {}
        self._lex_ids_np: dict[str, Any] = {}
        self._lex_wts_np: dict[str, Any] = {}
        self._dense_idf: dict[int, float] = {}
        self._dense_ids: list[array[int]] = []
        self._dense_wts: list[array[float]] = []
        self._dense_ids_np: list[Any] = []
        self._dense_wts_np: list[Any] = []
        self._has_dense_proxy = build_dense_proxy

        lex_ids, lex_tfs, chunk_offsets, chunk_buckets, chunk_counts, subword_df, total_len = self._index_chunks(
            effective_chunks, build_dense_proxy
        )
        self._avgdl = (total_len / len(self._metas)) if total_len > 0 else 1.0
        self._finalize_lexical(lex_ids, lex_tfs)
        lex_ids.clear()
        lex_tfs.clear()
        if build_dense_proxy and self._metas:
            self._finalize_dense_proxy(chunk_offsets, chunk_buckets, chunk_counts, subword_df)
            del chunk_offsets[:], chunk_buckets[:], chunk_counts[:]

    def _build_toc_map(
        self,
        pages: Sequence[PageRecord],
        sections: Sequence[SectionRecord],
    ) -> dict[str, tuple[dict[str, object], ...]]:
        anchor_to_page = {
            (pg.document_id, pg.printed_page[1:]): pg.pdf_page
            for pg in pages
            if pg.printed_page and pg.printed_page.startswith("#")
        }
        toc_by_doc: dict[str, list[dict[str, object]]] = defaultdict(list)
        for sec in sections:
            pdf_page = resolve_section_page(sec.document_id, sec.anchor, anchor_to_page)
            toc_by_doc[sec.document_id].append(
                {
                    "title": sec.heading,
                    "heading": sec.heading,
                    "level": sec.level,
                    "anchor": sec.anchor,
                    "pdf_page": pdf_page,
                    "printed_page": f"#{sec.anchor}",
                }
            )
        for entries in toc_by_doc.values():
            entries.sort(key=lambda e: (int(str(e["pdf_page"])), int(str(e["level"])), str(e["title"])))
        return {did: tuple(entries) for did, entries in toc_by_doc.items()}

    def _chunks_from_pages(self, pages: Sequence[PageRecord]) -> list[ChunkRecord]:
        out: list[ChunkRecord] = []
        for pg in pages:
            doc = self._docs.get(pg.document_id)
            out.append(
                ChunkRecord(
                    chunk_id=f"{pg.document_id}:p{pg.pdf_page}",
                    document_id=pg.document_id,
                    corpus=doc.corpus if doc is not None else "docs",
                    text=pg.text,
                    pdf_page=pg.pdf_page,
                    anchor=pg.printed_page[1:] if pg.printed_page and pg.printed_page.startswith("#") else None,
                )
            )
        return out

    @staticmethod
    def _record_dense_chunk(
        tokens: Sequence[str],
        vocab_memo: dict[str, tuple[tuple[int, int], ...]],
        chunk_buckets: array[int],
        chunk_counts: array[int],
        chunk_offsets: array[int],
        subword_df: list[int],
    ) -> None:
        sw = _subword_features_from_words(tokens, vocab_memo)
        for bucket, cnt in sorted(sw.items()):
            chunk_buckets.append(bucket)
            chunk_counts.append(cnt)
            subword_df[bucket] += 1
        chunk_offsets.append(len(chunk_buckets))

    def _index_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        build_dense_proxy: bool,
    ) -> tuple[
        dict[str, array[int]],
        dict[str, array[int]],
        array[int],
        array[int],
        array[int],
        list[int],
        int,
    ]:
        lex_ids: dict[str, array[int]] = defaultdict(lambda: array("I"))
        lex_tfs: dict[str, array[int]] = defaultdict(lambda: array("I"))
        chunk_offsets: array[int] = array("I", [0])
        chunk_buckets: array[int] = array("H")
        chunk_counts: array[int] = array("I")
        subword_df = [0] * _SUBWORD_BUCKETS
        vocab_memo: dict[str, tuple[tuple[int, int], ...]] = {}
        corpus_ids: dict[str, array[int]] = defaultdict(lambda: array("I"))
        doc_ids: dict[str, array[int]] = defaultdict(lambda: array("I"))
        total_len = 0

        for idx, ch in enumerate(chunks):
            doc = self._docs.get(ch.document_id)
            title = doc.title if doc is not None else ch.document_id
            pdf_page = int(ch.pdf_page) if ch.pdf_page is not None else 1
            pg_rec = self._pages.get((ch.document_id, pdf_page))
            tokens = tokenize_words(f"{title} {ch.text}")
            for tok, cnt in Counter(tokens).items():
                lex_ids[tok].append(idx)
                lex_tfs[tok].append(cnt)
            total_len += len(tokens)
            corpus_ids[ch.corpus].append(idx)
            doc_ids[ch.document_id].append(idx)
            self._metas.append(
                _ChunkMeta(
                    chunk_id=ch.chunk_id,
                    document_id=ch.document_id,
                    corpus=ch.corpus,
                    title=title,
                    pdf_page=pdf_page,
                    printed_page=pg_rec.printed_page if pg_rec is not None else None,
                    anchor=ch.anchor,
                    text=ch.text,
                    length=len(tokens),
                )
            )
            if build_dense_proxy:
                self._record_dense_chunk(tokens, vocab_memo, chunk_buckets, chunk_counts, chunk_offsets, subword_df)

        self._corpus_chunk_ids = dict(corpus_ids)
        self._doc_chunk_ids = dict(doc_ids)
        if self._use_numpy and _np is not None:
            self._corpus_chunk_ids_np = {k: _np.frombuffer(v, dtype=_np.uint32) for k, v in corpus_ids.items()}
            self._doc_chunk_ids_np = {k: _np.frombuffer(v, dtype=_np.uint32) for k, v in doc_ids.items()}
        return lex_ids, lex_tfs, chunk_offsets, chunk_buckets, chunk_counts, subword_df, total_len

    def _finalize_lexical(
        self,
        lex_ids: dict[str, array[int]],
        lex_tfs: dict[str, array[int]],
    ) -> None:
        n_docs = max(1, len(self._metas))
        k1 = self._k1
        b = self._b
        k1_plus_1 = k1 + 1.0
        k1_norms = [k1 * (1.0 - b + b * (m.length / self._avgdl)) for m in self._metas]
        for tok, ids_arr in lex_ids.items():
            df = len(ids_arr)
            self._lex_df[tok] = df
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            tfs_arr = lex_tfs[tok]
            wts_arr = array(
                "d",
                (idf * (freq * k1_plus_1 / (freq + k1_norms[idx])) for idx, freq in zip(ids_arr, tfs_arr, strict=True)),
            )
            self._lex_ids[tok] = ids_arr
            self._lex_wts[tok] = wts_arr
            if self._use_numpy and _np is not None:
                self._lex_ids_np[tok] = _np.frombuffer(ids_arr, dtype=_np.uint32)
                self._lex_wts_np[tok] = _np.frombuffer(wts_arr, dtype=_np.float64)

    @staticmethod
    def _populate_dense_buckets(
        n_chunks: int,
        chunk_offsets: array[int],
        chunk_buckets: array[int],
        chunk_counts: array[int],
        dense_idf: dict[int, float],
    ) -> tuple[list[array[int]], list[array[float]]]:
        bucket_ids: list[array[int]] = [array("I") for _ in range(_SUBWORD_BUCKETS)]
        bucket_wts: list[array[float]] = [array("d") for _ in range(_SUBWORD_BUCKETS)]
        log = math.log
        sqrt = math.sqrt
        for idx in range(n_chunks):
            lo = chunk_offsets[idx]
            hi = chunk_offsets[idx + 1]
            if lo == hi:
                continue
            weights = [(1.0 + log(chunk_counts[pos])) * dense_idf[chunk_buckets[pos]] for pos in range(lo, hi)]
            norm = sqrt(sum(w * w for w in weights))
            if norm <= 0.0:
                continue
            for pos, w in zip(range(lo, hi), weights, strict=True):
                b = chunk_buckets[pos]
                bucket_ids[b].append(idx)
                bucket_wts[b].append(w / norm)
        return bucket_ids, bucket_wts

    def _finalize_dense_proxy(
        self,
        chunk_offsets: array[int],
        chunk_buckets: array[int],
        chunk_counts: array[int],
        subword_df: Sequence[int],
    ) -> None:
        n_chunks = max(1, len(self._metas))
        dense_idf = self._dense_idf
        for bucket, df in enumerate(subword_df):
            if df > 0:
                dense_idf[bucket] = math.log(1.0 + (n_chunks - df + 0.5) / (df + 0.5))
        bucket_ids, bucket_wts = self._populate_dense_buckets(
            len(self._metas), chunk_offsets, chunk_buckets, chunk_counts, dense_idf
        )
        self._dense_ids = [arr or _EMPTY_U32 for arr in bucket_ids]
        self._dense_wts = [arr or _EMPTY_F64 for arr in bucket_wts]
        if self._use_numpy and _np is not None:
            self._dense_ids_np = [_np.frombuffer(arr, dtype=_np.uint32) if arr else None for arr in self._dense_ids]
            self._dense_wts_np = [_np.frombuffer(arr, dtype=_np.float64) if arr else None for arr in self._dense_wts]

    @classmethod
    def from_built_corpus(
        cls,
        built: BuiltCorpus,
        *,
        build_dense_proxy: bool = True,
        use_numpy: bool | None = None,
    ) -> ParquetChunkIndex:
        return cls(
            built.documents,
            built.pages,
            built.sections,
            built.chunks,
            build_dense_proxy=build_dense_proxy,
            use_numpy=use_numpy,
        )

    @property
    def chunk_count(self) -> int:
        return len(self._metas)

    @property
    def page_count(self) -> int:
        return len(self._pages)

    @property
    def document_count(self) -> int:
        return len(self._docs)

    def _to_hit(self, idx: int, score: float) -> ChunkSearchHit:
        m = self._metas[idx]
        return ChunkSearchHit(
            chunk_id=m.chunk_id,
            document_id=m.document_id,
            corpus=m.corpus,
            title=m.title,
            pdf_page=m.pdf_page,
            printed_page=m.printed_page,
            anchor=m.anchor,
            score=round(score, 6),
            text=m.text,
            snippet=m.text[:260],
        )

    def _candidate_indices_stdlib(self, corpus: str, document_id: str) -> array[int] | None:
        if not corpus and not document_id:
            return None
        if document_id:
            doc_ids = self._doc_chunk_ids.get(document_id)
            if not doc_ids:
                return _EMPTY_U32
            if not corpus:
                return doc_ids
            return array("I", (i for i in doc_ids if self._metas[i].corpus == corpus))
        return self._corpus_chunk_ids.get(corpus, _EMPTY_U32)

    def _candidate_indices_numpy(self, corpus: str, document_id: str) -> Any | None:
        assert _np is not None
        if not corpus and not document_id:
            return None
        if document_id:
            doc_np = self._doc_chunk_ids_np.get(document_id)
            if doc_np is None or len(doc_np) == 0:
                return _np.empty(0, dtype=_np.uint32)
            if not corpus:
                return doc_np
            filtered = [i for i in self._doc_chunk_ids[document_id] if self._metas[i].corpus == corpus]
            return _np.asarray(filtered, dtype=_np.uint32)
        corpus_np = self._corpus_chunk_ids_np.get(corpus)
        return corpus_np if corpus_np is not None else _np.empty(0, dtype=_np.uint32)

    def _rank_top_k_stdlib(
        self,
        scores: list[float],
        cand_arr: array[int] | None,
        k: int,
    ) -> list[tuple[int, float]]:
        if cand_arr is None:
            pairs = [(idx, sc) for idx, sc in enumerate(scores) if sc > 0.0]
        else:
            pairs = [(idx, scores[idx]) for idx in cand_arr if scores[idx] > 0.0]
        if not pairs:
            return []
        metas = self._metas
        return heapq.nsmallest(
            k,
            pairs,
            key=lambda pair: (-pair[1], metas[pair[0]].document_id, metas[pair[0]].pdf_page),
        )

    def _rank_top_k_numpy(
        self,
        scores: Any,
        cand_np: Any | None,
        k: int,
    ) -> list[tuple[int, float]]:
        assert _np is not None
        if cand_np is None:
            nz = _np.flatnonzero(scores > 0.0)
            cand_ids = nz
            cand_scores = scores[nz]
        else:
            if len(cand_np) == 0:
                return []
            sub = scores[cand_np]
            mask = sub > 0.0
            cand_ids = cand_np[mask]
            cand_scores = sub[mask]
        n_cand = len(cand_ids)
        if n_cand == 0:
            return []
        if n_cand > k:
            # Keep every candidate tied at the k-th cutoff before exact tie-break sorting.
            cutoff = float(_np.partition(cand_scores, n_cand - k)[n_cand - k])
            top_mask = cand_scores >= cutoff
            cand_ids = cand_ids[top_mask]
            cand_scores = cand_scores[top_mask]
        metas = self._metas
        pairs = list(zip(cand_ids.tolist(), cand_scores.tolist(), strict=True))
        pairs.sort(key=lambda pair: (-pair[1], metas[pair[0]].document_id, metas[pair[0]].pdf_page))
        return pairs[:k]

    def _search_lexical_numpy(
        self,
        q_counts: Counter[str],
        corpus: str,
        document_id: str,
        k: int,
    ) -> list[ChunkSearchHit]:
        assert _np is not None
        cand_np = self._candidate_indices_numpy(corpus, document_id)
        if cand_np is not None and len(cand_np) == 0:
            return []
        scores_np = _np.zeros(len(self._metas), dtype=_np.float64)
        for tok, q_cnt in q_counts.items():
            ids_np = self._lex_ids_np.get(tok)
            if ids_np is None:
                continue
            wts_np = self._lex_wts_np[tok]
            scores_np[ids_np] += wts_np if q_cnt == 1 else q_cnt * wts_np
        ranked = self._rank_top_k_numpy(scores_np, cand_np, k)
        return list(starmap(self._to_hit, ranked))

    def _search_lexical_stdlib(
        self,
        q_counts: Counter[str],
        corpus: str,
        document_id: str,
        k: int,
    ) -> list[ChunkSearchHit]:
        cand_arr = self._candidate_indices_stdlib(corpus, document_id)
        if cand_arr is not None and not cand_arr:
            return []
        scores = [0.0] * len(self._metas)
        for tok, q_cnt in q_counts.items():
            ids_arr = self._lex_ids.get(tok)
            if ids_arr is None:
                continue
            for idx, w in zip(ids_arr, self._lex_wts[tok], strict=True):
                scores[idx] += w if q_cnt == 1 else q_cnt * w
        ranked = self._rank_top_k_stdlib(scores, cand_arr, k)
        return list(starmap(self._to_hit, ranked))

    def search_lexical(
        self,
        query: str,
        *,
        terms: str = "",
        corpus: str = "",
        document_id: str = "",
        k: int = 10,
    ) -> list[ChunkSearchHit]:
        """Fast inverted-index Okapi BM25 lexical search over indexed chunks."""
        if k <= 0 or not self._metas:
            return []
        q_tokens = tokenize_words(f"{query} {terms}")
        if not q_tokens:
            return []
        q_counts = Counter(q_tokens)
        if self._use_numpy and _np is not None:
            return self._search_lexical_numpy(q_counts, corpus, document_id, k)
        return self._search_lexical_stdlib(q_counts, corpus, document_id, k)

    def _dense_query_vector(self, query_text: str) -> list[tuple[int, float]]:
        sw = _subword_features(query_text)
        raw = [(b, (1.0 + math.log(cnt)) * self._dense_idf[b]) for b, cnt in sorted(sw.items()) if b in self._dense_idf]
        norm = math.sqrt(sum(w * w for _, w in raw))
        if norm <= 0.0:
            return []
        return [(b, w / norm) for b, w in raw]

    def _search_dense_numpy(
        self,
        unit_q: list[tuple[int, float]],
        corpus: str,
        document_id: str,
        k: int,
    ) -> list[ChunkSearchHit]:
        assert _np is not None
        cand_np = self._candidate_indices_numpy(corpus, document_id)
        if cand_np is not None and len(cand_np) == 0:
            return []
        scores_np = _np.zeros(len(self._metas), dtype=_np.float64)
        ids_list = self._dense_ids_np
        wts_list = self._dense_wts_np
        for bucket, qw in unit_q:
            b_ids = ids_list[bucket]
            if b_ids is not None:
                scores_np[b_ids] += qw * wts_list[bucket]
        ranked = self._rank_top_k_numpy(scores_np, cand_np, k)
        return [self._to_hit(idx, min(1.0, max(0.0, score))) for idx, score in ranked]

    def _search_dense_stdlib(
        self,
        unit_q: list[tuple[int, float]],
        corpus: str,
        document_id: str,
        k: int,
    ) -> list[ChunkSearchHit]:
        cand_arr = self._candidate_indices_stdlib(corpus, document_id)
        if cand_arr is not None and not cand_arr:
            return []
        scores = [0.0] * len(self._metas)
        dense_ids = self._dense_ids
        dense_wts = self._dense_wts
        for bucket, qw in unit_q:
            b_ids = dense_ids[bucket]
            if not b_ids:
                continue
            for idx, doc_w in zip(b_ids, dense_wts[bucket], strict=True):
                scores[idx] += qw * doc_w
        ranked = self._rank_top_k_stdlib(scores, cand_arr, k)
        return [self._to_hit(idx, min(1.0, max(0.0, score))) for idx, score in ranked]

    def search_dense_proxy(
        self,
        query: str,
        *,
        terms: str = "",
        corpus: str = "",
        document_id: str = "",
        k: int = 10,
    ) -> list[ChunkSearchHit]:
        """Deterministic hashed char-4gram + stem TF-IDF cosine similarity (zero-GPU dense proxy)."""
        if k <= 0 or not self._has_dense_proxy or not self._metas:
            return []
        unit_q = self._dense_query_vector(f"{query} {terms}")
        if not unit_q:
            return []
        if self._use_numpy and _np is not None:
            return self._search_dense_numpy(unit_q, corpus, document_id, k)
        return self._search_dense_stdlib(unit_q, corpus, document_id, k)

    def search_hybrid(
        self,
        query: str,
        *,
        terms: str = "",
        corpus: str = "",
        document_id: str = "",
        k: int = 5,
        pool_k: int = 20,
        fusion: FusionParams | None = None,
        pair_scorer: Callable[[str, Sequence[ChunkSearchHit]], Sequence[float]] | None = None,
    ) -> MultiChannelRetrieval:
        """Run lexical + dense-proxy hybrid search with convex rank-score fusion and optional pair reranker."""
        if k <= 0:
            return MultiChannelRetrieval(
                query=query,
                terms=terms,
                corpus=corpus or "all",
                lexical_hits=(),
                dense_hits=(),
                fused_hits=(),
                rerank_scores=(),
                ranked_hits=(),
            )
        fetch = max(k, pool_k)
        lex_hits = self.search_lexical(query, terms=terms, corpus=corpus, document_id=document_id, k=fetch)
        dense_hits = self.search_dense_proxy(query, terms=terms, corpus=corpus, document_id=document_id, k=fetch)
        fused = convex_rank_score_fusion(
            [(h, h.score) for h in dense_hits],
            [(h, h.score) for h in lex_hits],
            key=lambda h: h.chunk_id,
            limit=fetch,
            params=fusion,
        )

        rerank_scores: list[float] = []
        if pair_scorer is not None and fused:
            candidates = [cand.item for cand in fused]
            raw_rr = [float(s) for s in pair_scorer(query, candidates)]
            rerank_scores = raw_rr
            ordered = sorted(
                zip(candidates, raw_rr, strict=True),
                key=lambda pair: (-pair[1], pair[0].document_id, pair[0].pdf_page),
            )
            ranked_hits = tuple(
                ChunkSearchHit(
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    corpus=hit.corpus,
                    title=hit.title,
                    pdf_page=hit.pdf_page,
                    printed_page=hit.printed_page,
                    anchor=hit.anchor,
                    score=round(score, 6),
                    text=hit.text,
                    snippet=hit.snippet,
                )
                for hit, score in ordered[:k]
            )
        else:
            ranked_hits = tuple(
                ChunkSearchHit(
                    chunk_id=cand.item.chunk_id,
                    document_id=cand.item.document_id,
                    corpus=cand.item.corpus,
                    title=cand.item.title,
                    pdf_page=cand.item.pdf_page,
                    printed_page=cand.item.printed_page,
                    anchor=cand.item.anchor,
                    score=cand.fused_score,
                    text=cand.item.text,
                    snippet=cand.item.snippet,
                )
                for cand in fused[:k]
            )

        return MultiChannelRetrieval(
            query=query,
            terms=terms,
            corpus=corpus or "all",
            lexical_hits=tuple(lex_hits),
            dense_hits=tuple(dense_hits),
            fused_hits=tuple(fused),
            rerank_scores=tuple(rerank_scores),
            ranked_hits=ranked_hits,
        )

    def read_page(self, document_id: str, pdf_page: int) -> str | None:
        pg = self._pages.get((document_id, pdf_page))
        return pg.text if pg is not None else None

    def read_toc(self, document_id: str) -> list[dict[str, object]]:
        doc = self._docs.get(document_id)
        if doc is None or not doc.has_toc:
            return []
        sections = self._toc_by_doc.get(document_id)
        if sections:
            return [dict(entry) for entry in sections]
        doc_pages = sorted(
            (p for (did, _), p in self._pages.items() if did == document_id),
            key=lambda p: p.pdf_page,
        )
        return [{"pdf_page": p.pdf_page, "printed_page": p.printed_page, "preview": p.text[:80]} for p in doc_pages]
