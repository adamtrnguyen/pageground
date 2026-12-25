"""Shared strongly typed offline fakes for PageGround tests (zero `monkeypatch`, zero `typing.Any`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path


class FakeLanceQuery:
    """Typed in-memory stand-in for a LanceDB table query builder supporting `.where().limit().to_list()`."""

    def __init__(self, rows: Sequence[Mapping[str, object]], query_text: str = "") -> None:
        self._rows: list[dict[str, object]] = [dict(r) for r in rows]
        self._query_text = query_text.lower()
        self._limit = len(self._rows)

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

    def to_list(self) -> list[dict[str, object]]:
        if not self._query_text:
            return self._rows[: self._limit]
        q_toks = {tok for tok in self._query_text.split() if len(tok) > 2}
        scored: list[tuple[float, dict[str, object]]] = []
        for row in self._rows:
            txt = str(row.get("text", "")).lower()
            hits = sum(1 for tok in q_toks if tok in txt)
            if hits > 0:
                scored.append((float(hits), {**row, "_score": float(hits)}))
        scored.sort(key=lambda pair: -pair[0])
        return [row for _, row in scored[: self._limit]]


class FakeLanceTable:
    """Typed in-memory stand-in for a LanceDB table supporting FTS indexing and querying."""

    def __init__(self, rows: Sequence[Mapping[str, object]]) -> None:
        self.rows: list[dict[str, object]] = [dict(r) for r in rows]
        self.fts_columns: list[str] = []

    def create_fts_index(self, column: str, *, replace: bool = True) -> None:
        del replace
        self.fts_columns.append(column)

    def search(self, query_text: str | None = None, query_type: str | None = None) -> FakeLanceQuery:
        del query_type
        return FakeLanceQuery(self.rows, query_text or "")


class FakeLanceDBConnection:
    """Typed in-memory stand-in for a LanceDB database connection."""

    def __init__(self) -> None:
        self.tables: dict[str, FakeLanceTable] = {}

    def create_table(
        self,
        name: str,
        data: Sequence[Mapping[str, object]],
        mode: str = "overwrite",
    ) -> FakeLanceTable:
        del mode
        tbl = FakeLanceTable(data)
        self.tables[name] = tbl
        return tbl

    def open_table(self, name: str) -> FakeLanceTable:
        return self.tables[name]

    def list_tables(self) -> list[str]:
        return sorted(self.tables)


class FakeLanceDBModule:
    """Typed injectable stand-in for the optional `lancedb` module."""

    def __init__(self) -> None:
        self.connected_paths: list[str] = []
        self.connections: dict[str, FakeLanceDBConnection] = {}

    def connect(self, path: str) -> FakeLanceDBConnection:
        self.connected_paths.append(path)
        Path(path).mkdir(parents=True, exist_ok=True)
        return self.connections.setdefault(path, FakeLanceDBConnection())

    @property
    def last_connection(self) -> FakeLanceDBConnection:
        return self.connections[self.connected_paths[-1]]
