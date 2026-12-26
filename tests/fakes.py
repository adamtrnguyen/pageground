"""Shared strongly typed offline fakes for PageGround tests (zero `monkeypatch`, zero `typing.Any`)."""

from __future__ import annotations

import math
import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STRICT_FTS_SYNTAX_RE = re.compile(r'[:()"\-/]')
_STRICT_FTS_BOOL_RE = re.compile(r"\b(?:AND|OR|NOT)\b")


@dataclass(frozen=True)
class FakeLanceIndex:
    """Typed stand-in for a LanceDB table index descriptor returned by `list_indices()`."""

    index_type: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class FakeMatchQuery:
    """Typed stand-in for `lancedb.query.MatchQuery(query, column)`."""

    query: str
    column: str


class FakeLanceQueryNamespace:
    """Typed stand-in for the `lancedb.query` submodule."""

    MatchQuery = FakeMatchQuery


class FakeLanceSchema:
    """Typed stand-in for a LanceDB table PyArrow schema exposing `.names`."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names: list[str] = list(names)


class FakeLanceQuery:
    """Typed in-memory stand-in for a LanceDB table query builder supporting vector, FTS, and filter chains."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, object]],
        *,
        query_text: str = "",
        query_column: str = "text",
        query_vector: Sequence[float] | None = None,
    ) -> None:
        self._rows: list[dict[str, object]] = [dict(r) for r in rows]
        self._query_text = query_text
        self._query_column = query_column
        self._query_vector = [float(x) for x in query_vector] if query_vector is not None else None
        self._distance_metric = "cosine"
        self._selected: list[str] | None = None
        self._limit = len(self._rows)

    def distance_type(self, metric: str) -> FakeLanceQuery:
        self._distance_metric = metric.strip().lower()
        return self

    def nprobes(self, count: int) -> FakeLanceQuery:
        del count
        return self

    def bypass_vector_index(self) -> FakeLanceQuery:
        return self

    def select(self, columns: Sequence[str]) -> FakeLanceQuery:
        self._selected = list(columns)
        return self

    def where(self, expr: str, prefilter: bool = True) -> FakeLanceQuery:
        del prefilter
        filtered = self._rows
        for clause in expr.split(" AND "):
            key, val = (part.strip() for part in clause.split("=", maxsplit=1))
            if val.startswith("'") and val.endswith("'"):
                target_str = val[1:-1].replace("''", "'")
                filtered = [row for row in filtered if str(row.get(key)) == target_str]
            else:
                target_int = int(val)
                filtered = [row for row in filtered if int(str(row.get(key, -1))) == target_int]
        self._rows = filtered
        return self

    def limit(self, n: int) -> FakeLanceQuery:
        self._limit = n
        return self

    def _project(self, rows: list[dict[str, object]]) -> list[dict[str, object]]:
        if self._selected is None:
            return rows
        return [{k: row[k] for k in self._selected if k in row} for row in rows]

    def _vector_distance(self, query_vec: Sequence[float], row_vec: Sequence[float]) -> float:
        if len(query_vec) != len(row_vec) or not query_vec:
            return 1.0
        if self._distance_metric == "l2":
            return sum((a - b) ** 2 for a, b in zip(query_vec, row_vec, strict=True))
        dot = sum(a * b for a, b in zip(query_vec, row_vec, strict=True))
        if self._distance_metric == "dot":
            return 1.0 - dot
        na = math.sqrt(sum(a * a for a in query_vec))
        nb = math.sqrt(sum(b * b for b in row_vec))
        if na <= 0.0 or nb <= 0.0:
            return 1.0
        return 1.0 - (dot / (na * nb))

    def to_list(self) -> list[dict[str, object]]:
        if self._query_vector is not None:
            scored_vec: list[tuple[float, dict[str, object]]] = []
            for row in self._rows:
                raw_vec = row.get("vector")
                if isinstance(raw_vec, Sequence) and not isinstance(raw_vec, (str, bytes)):
                    row_vec = [float(x) for x in raw_vec]
                    dist = self._vector_distance(self._query_vector, row_vec)
                    scored_vec.append((dist, {**row, "_distance": dist}))
            scored_vec.sort(key=operator.itemgetter(0))
            return self._project([row for _, row in scored_vec[: self._limit]])

        if not self._query_text:
            return self._project(self._rows[: self._limit])

        q_toks = {tok for tok in _TOKEN_RE.findall(self._query_text.lower()) if len(tok) > 2}
        scored: list[tuple[float, dict[str, object]]] = []
        for row in self._rows:
            txt = str(row.get(self._query_column, "")).lower()
            hits = sum(1 for tok in q_toks if tok in txt)
            if hits > 0:
                scored.append((float(hits), {**row, "_score": float(hits)}))
        scored.sort(key=lambda pair: -pair[0])
        return self._project([row for _, row in scored[: self._limit]])


class FakeLanceTable:
    """Typed in-memory stand-in for a LanceDB table supporting FTS, vector search, and index inspection."""

    def __init__(self, rows: Sequence[Mapping[str, object]], *, strict_fts_syntax: bool = False) -> None:
        self.rows: list[dict[str, object]] = [dict(r) for r in rows]
        self.fts_columns: list[str] = []
        self.strict_fts_syntax = strict_fts_syntax
        self.search_calls: list[tuple[object, str | None]] = []
        col_names = list(self.rows[0].keys()) if self.rows else []
        self.schema = FakeLanceSchema(col_names)

    def create_fts_index(self, column: str, *, replace: bool = True) -> None:
        del replace
        if column not in self.fts_columns:
            self.fts_columns.append(column)

    def list_indices(self) -> list[FakeLanceIndex]:
        return [FakeLanceIndex(index_type="FTS", columns=(col,)) for col in self.fts_columns]

    def search(self, query_text: object = None, query_type: str | None = None) -> FakeLanceQuery:
        self.search_calls.append((query_text, query_type))
        if isinstance(query_text, FakeMatchQuery):
            return FakeLanceQuery(self.rows, query_text=query_text.query, query_column=query_text.column)
        if isinstance(query_text, Sequence) and not isinstance(query_text, (str, bytes)):
            vec = [float(x) for x in query_text]
            return FakeLanceQuery(self.rows, query_vector=vec)
        if isinstance(query_text, str):
            if (
                query_type == "fts"
                and self.strict_fts_syntax
                and (_STRICT_FTS_SYNTAX_RE.search(query_text) or _STRICT_FTS_BOOL_RE.search(query_text))
            ):
                raise ValueError(f"unsanitized FTS syntax error in query: {query_text!r}")
            return FakeLanceQuery(self.rows, query_text=query_text)
        return FakeLanceQuery(self.rows)


class FakeLanceDBConnection:
    """Typed in-memory stand-in for a LanceDB database connection."""

    def __init__(self, *, strict_fts_syntax: bool = False) -> None:
        self.tables: dict[str, FakeLanceTable] = {}
        self._strict_fts_syntax = strict_fts_syntax

    def create_table(
        self,
        name: str,
        data: Sequence[Mapping[str, object]],
        mode: str = "overwrite",
    ) -> FakeLanceTable:
        del mode
        tbl = FakeLanceTable(data, strict_fts_syntax=self._strict_fts_syntax)
        self.tables[name] = tbl
        return tbl

    def open_table(self, name: str) -> FakeLanceTable:
        return self.tables[name]

    def list_tables(self) -> list[str]:
        return sorted(self.tables)


class FakeLanceDBModule:
    """Typed injectable stand-in for the optional `lancedb` module."""

    def __init__(self, *, with_query_module: bool = True, strict_fts_syntax: bool = False) -> None:
        self.connected_paths: list[str] = []
        self.connections: dict[str, FakeLanceDBConnection] = {}
        self._strict_fts_syntax = strict_fts_syntax
        if with_query_module:
            self.query = FakeLanceQueryNamespace()

    def connect(self, path: str) -> FakeLanceDBConnection:
        self.connected_paths.append(path)
        Path(path).mkdir(parents=True, exist_ok=True)
        return self.connections.setdefault(path, FakeLanceDBConnection(strict_fts_syntax=self._strict_fts_syntax))

    @property
    def last_connection(self) -> FakeLanceDBConnection:
        return self.connections[self.connected_paths[-1]]
