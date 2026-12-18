"""Shared HTTP fetcher callables and dry-run target records for open-license corpus sources."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

FetchBytesFn = Callable[[str], bytes]
FetchTextFn = Callable[[str], str]

DEFAULT_USER_AGENT: Final[str] = "PageGround/0.1 (+https://github.com/adamtrnguyen/pageground)"


@dataclass(frozen=True)
class PlannedTarget:
    """Dry-run descriptor for one planned open-license corpus fetch target."""

    source: str
    target_id: str
    title: str
    license: str
    url: str


def default_fetch_bytes(url: str, *, timeout_s: float = 60.0) -> bytes:
    """Fetch raw bytes over HTTP(S) using `httpx` with redirect following."""
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` to fetch corpus sources over HTTP.") from exc
    with httpx.Client(follow_redirects=True, timeout=timeout_s, headers={"User-Agent": DEFAULT_USER_AGENT}) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return bytes(resp.content)


def default_fetch_text(url: str, *, timeout_s: float = 30.0) -> str:
    """Fetch UTF-8 text over HTTP(S) using `httpx` with redirect following."""
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` to fetch corpus sources over HTTP.") from exc
    with httpx.Client(follow_redirects=True, timeout=timeout_s, headers={"User-Agent": DEFAULT_USER_AGENT}) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return str(resp.text)
