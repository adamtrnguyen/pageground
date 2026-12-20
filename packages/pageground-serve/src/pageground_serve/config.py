"""Serving configuration and data-driven corpus registry for `pageground-serve`."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from pageground_core.abstention import AbstentionConfig
from pageground_core.retrieval import FusionParams


@dataclass(frozen=True)
class CorpusSpec:
    """Declarative specification for one served corpus (zero hardcoded corpus names)."""

    name: str
    db_path: str
    description: str = ""
    readable: bool = True
    fetch_k: int = 20
    nprobes: int = 0
    fusion: FusionParams = field(default_factory=FusionParams)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("corpus name must not be blank")
        if self.fetch_k < 1:
            raise ValueError(f"corpus {self.name!r}: fetch_k must be >= 1, got {self.fetch_k}")
        if self.nprobes < 0:
            raise ValueError(f"corpus {self.name!r}: nprobes must be >= 0, got {self.nprobes}")


class CorpusRegistry:
    """Immutable, data-driven registry of configured corpora."""

    def __init__(self, specs: Iterable[CorpusSpec] = ()) -> None:
        by_name: dict[str, CorpusSpec] = {}
        for spec in specs:
            if spec.name in by_name:
                raise ValueError(f"duplicate corpus specification for {spec.name!r}")
            by_name[spec.name] = spec
        self._specs: dict[str, CorpusSpec] = by_name

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._specs

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def readable_names(self) -> tuple[str, ...]:
        return tuple(sorted(name for name, spec in self._specs.items() if spec.readable))

    def specs(self) -> tuple[CorpusSpec, ...]:
        return tuple(self._specs[name] for name in sorted(self._specs))

    def get(self, name: str) -> CorpusSpec | None:
        return self._specs.get(name)

    def require(self, name: str) -> CorpusSpec:
        spec = self._specs.get(name)
        if spec is None:
            known = ", ".join(self.names()) or "none"
            raise KeyError(f"unknown corpus {name!r} (registered: {known})")
        return spec


@dataclass(frozen=True)
class ServeSettings:
    """Runtime settings for `pageground-serve` (overridable via `PAGEGROUND_SERVE_*` env vars)."""

    service_name: str = "pageground-serve"
    host: str = "127.0.0.1"
    port: int = 8300
    device: str = "cpu"
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank: bool = True
    idle_timeout_s: float = 1800.0
    corpora: tuple[CorpusSpec, ...] = ()
    abstention: AbstentionConfig = field(default_factory=AbstentionConfig)

    def __post_init__(self) -> None:
        if not self.service_name.strip():
            raise ValueError("service_name must not be blank")
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port must be in 1..65535, got {self.port}")
        if self.idle_timeout_s < 0.0:
            raise ValueError(f"idle_timeout_s must be >= 0, got {self.idle_timeout_s}")

    def registry(self) -> CorpusRegistry:
        return CorpusRegistry(self.corpora)

    @classmethod
    def from_env(
        cls,
        *,
        corpora: Iterable[CorpusSpec] = (),
        environ: Mapping[str, str] | None = None,
    ) -> ServeSettings:
        """Build settings from `PAGEGROUND_SERVE_*` environment variables."""
        env = os.environ if environ is None else environ
        rerank_raw = env.get("PAGEGROUND_SERVE_RERANK", "true").strip().lower()
        return cls(
            service_name=env.get("PAGEGROUND_SERVE_NAME", "pageground-serve"),
            host=env.get("PAGEGROUND_SERVE_HOST", "127.0.0.1"),
            port=int(env.get("PAGEGROUND_SERVE_PORT", "8300")),
            device=env.get("PAGEGROUND_SERVE_DEVICE", "cpu"),
            embed_model=env.get("PAGEGROUND_SERVE_EMBED_MODEL", "BAAI/bge-m3"),
            rerank_model=env.get("PAGEGROUND_SERVE_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            rerank=rerank_raw not in {"0", "false", "no", "off"},
            idle_timeout_s=float(env.get("PAGEGROUND_SERVE_IDLE_TIMEOUT_S", "1800.0")),
            corpora=tuple(corpora),
        )
