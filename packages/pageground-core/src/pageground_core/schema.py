"""Canonical value objects and fail-closed open-license validation for PageGround."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

CorpusKind = Literal["books", "papers", "docs", "web"]
SuiteKind = Literal["abstention", "coverage", "factcheck", "section", "syntopical"]
SplitKind = Literal["dev", "holdout", "train"]

SUITES: Final[tuple[SuiteKind, ...]] = (
    "abstention",
    "coverage",
    "factcheck",
    "section",
    "syntopical",
)

_SUITES: Final[Mapping[str, SuiteKind]] = {
    "abstention": "abstention",
    "coverage": "coverage",
    "factcheck": "factcheck",
    "section": "section",
    "syntopical": "syntopical",
}
_SPLITS: Final[Mapping[str, SplitKind]] = {
    "dev": "dev",
    "holdout": "holdout",
    "train": "train",
}


def parse_suite(raw: object, *, default: SuiteKind = "abstention") -> SuiteKind:
    return _SUITES.get(str(raw).strip().lower(), default)


def parse_split(raw: object, *, default: SplitKind = "dev") -> SplitKind:
    return _SPLITS.get(str(raw).strip().lower(), default)


def coerce_int(raw: object, *, default: int) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, int):
        return raw
    if isinstance(raw, (float, str)):
        try:
            return int(raw)
        except ValueError:
            return default
    return default


ALLOWED_OPEN_LICENSES: Final[frozenset[str]] = frozenset(
    {
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "IETF-RFC",
        "Public-Domain",
    }
)


class LicenseViolationError(ValueError):
    """Raised when any document fails the fail-closed open-license SPDX allowlist gate."""


def validate_open_license(license_id: str, *, document_id: str = "") -> str:
    """Validate that LICENSE_ID is an allowlisted open-distribution SPDX identifier."""
    cleaned = license_id.strip()
    if cleaned not in ALLOWED_OPEN_LICENSES:
        prefix = f"document {document_id!r}: " if document_id else ""
        allowed = ", ".join(sorted(ALLOWED_OPEN_LICENSES))
        raise LicenseViolationError(f"{prefix}license {cleaned!r} is not in ALLOWED_OPEN_LICENSES ({allowed})")
    return cleaned


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    corpus: CorpusKind
    title: str
    license: str
    source_url: str
    year: int | None = None
    page_count: int = 1
    has_toc: bool = False
    sha256: str = ""

    def __post_init__(self) -> None:
        validate_open_license(self.license, document_id=self.document_id)


@dataclass(frozen=True)
class PageRecord:
    document_id: str
    pdf_page: int
    text: str
    printed_page: str | None = None


@dataclass(frozen=True)
class SectionRecord:
    document_id: str
    anchor: str
    heading: str
    level: int
    text: str


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    corpus: CorpusKind
    text: str
    pdf_page: int | None = None
    anchor: str | None = None


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    suite: SuiteKind
    split: SplitKind
    prompt: str
    expected: Mapping[str, object]
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TieredCostConfig:
    """Explicit monetary & latency cost schedule for T0 -> T1 -> T2 -> T3 retrieval tiers."""

    t0_local_usd: float = 0.0
    t1_write_through_usd: float = 0.0
    t2_free_noisy_usd: float = 0.0
    t3_paid_clean_usd: float = 0.005
    unnecessary_t3_penalty: float = 0.25
    turn_penalty: float = 0.02


@dataclass(frozen=True)
class RewardChannels:
    """Decoupled GDPO reward channels (normalized independently per group, never scalar-collapsed)."""

    format_score: float
    provenance_score: float
    task_score: float
    cost_score: float

    def weighted_scalar(
        self,
        *,
        w_format: float = 0.10,
        w_provenance: float = 0.35,
        w_task: float = 0.45,
        w_cost: float = 0.10,
    ) -> float:
        raw = (
            w_format * self.format_score
            + w_provenance * self.provenance_score
            + w_task * self.task_score
            + w_cost * self.cost_score
        )
        return round(max(-1.0, min(1.0, raw)), 6)

    def as_dict(self) -> dict[str, float]:
        return {
            "format": round(self.format_score, 6),
            "provenance": round(self.provenance_score, 6),
            "task": round(self.task_score, 6),
            "cost": round(self.cost_score, 6),
        }


@dataclass(frozen=True)
class WebTierDoc:
    document_id: str
    corpus: CorpusKind
    title: str
    license: str
    text: str

    def __post_init__(self) -> None:
        validate_open_license(self.license, document_id=self.document_id)


@dataclass(frozen=True)
class CorpusBundle:
    """Self-contained open-license corpus, pages, web tier snapshots, and benchmark tasks."""

    documents: tuple[DocumentRecord, ...]
    pages: tuple[PageRecord, ...]
    tasks: tuple[BenchTask, ...]
    web_t2: tuple[WebTierDoc, ...] = field(default_factory=tuple)
    web_t3: tuple[WebTierDoc, ...] = field(default_factory=tuple)

    def page_map(self) -> dict[tuple[str, int], str]:
        return {(p.document_id, p.pdf_page): p.text for p in self.pages}

    def lookup_page(self, document_id: str, pdf_page: int) -> str:
        return self.page_map().get((document_id, pdf_page), "")


def load_sample_bundle(path: Path) -> CorpusBundle:
    """Load and license-validate a JSON corpus+task bundle (such as `data/sample/mini_corpus.json`)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    docs = tuple(
        DocumentRecord(
            document_id=str(d["document_id"]),
            corpus=d["corpus"],
            title=str(d["title"]),
            license=str(d["license"]),
            source_url=str(d["source_url"]),
            year=int(d["year"]) if d.get("year") is not None else None,
            page_count=int(d.get("page_count", 1)),
            has_toc=bool(d.get("has_toc", False)),
            sha256=str(d.get("sha256", "")),
        )
        for d in raw.get("documents", [])
    )
    pages = tuple(
        PageRecord(
            document_id=str(p["document_id"]),
            pdf_page=int(p["pdf_page"]),
            printed_page=str(p["printed_page"]) if p.get("printed_page") is not None else None,
            text=str(p["text"]),
        )
        for p in raw.get("pages", [])
    )
    tasks = tuple(
        BenchTask(
            task_id=str(t["task_id"]),
            suite=t["suite"],
            split=t["split"],
            prompt=str(t["prompt"]),
            expected=dict(t.get("expected", {})),
            metadata=dict(t.get("metadata", {})) if isinstance(t.get("metadata"), Mapping) else {},
        )
        for t in raw.get("tasks", [])
    )
    web_tiers = raw.get("web_tiers", {})
    web_t2 = tuple(
        WebTierDoc(
            document_id=str(w["document_id"]),
            corpus="web",
            title=str(w["title"]),
            license=str(w["license"]),
            text=str(w["text"]),
        )
        for w in web_tiers.get("T2", [])
    )
    web_t3 = tuple(
        WebTierDoc(
            document_id=str(w["document_id"]),
            corpus="web",
            title=str(w["title"]),
            license=str(w["license"]),
            text=str(w["text"]),
        )
        for w in web_tiers.get("T3", [])
    )
    return CorpusBundle(documents=docs, pages=pages, tasks=tasks, web_t2=web_t2, web_t3=web_t3)


def _parse_task_entry(raw: Mapping[str, object], default_meta: Mapping[str, object]) -> BenchTask:
    extra_meta: dict[str, object] = dict(default_meta)
    raw_meta = raw.get("metadata")
    if isinstance(raw_meta, Mapping):
        extra_meta.update(raw_meta)
    for key in ("status", "human_verified", "corpus", "reference_citations", "negative_verification", "notes"):
        if key in raw and key not in extra_meta:
            extra_meta[key] = raw[key]
    raw_expected = raw.get("expected")
    expected: dict[str, object]
    if isinstance(raw_expected, Mapping):
        expected = dict(raw_expected)
    elif isinstance(raw.get("expected_json"), str):
        parsed_exp = json.loads(str(raw["expected_json"]))
        expected = dict(parsed_exp) if isinstance(parsed_exp, Mapping) else {}
    else:
        expected = {}
    return BenchTask(
        task_id=str(raw["task_id"]),
        suite=parse_suite(raw.get("suite")),
        split=parse_split(raw.get("split")),
        prompt=str(raw["prompt"]),
        expected=expected,
        metadata=extra_meta,
    )


def _load_jsonl_tasks(text: str) -> tuple[BenchTask, ...]:
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return tuple(_parse_task_entry(row, {}) for row in rows if isinstance(row, Mapping))


def _load_json_tasks(raw: object, path: Path) -> tuple[BenchTask, ...]:
    if isinstance(raw, list):
        return tuple(_parse_task_entry(row, {}) for row in raw if isinstance(row, Mapping))
    if isinstance(raw, Mapping):
        defaults = {
            key: raw[key] for key in ("status", "human_verified", "target_corpus_manifest_sha256") if key in raw
        }
        raw_tasks = raw.get("tasks", [])
        if isinstance(raw_tasks, list):
            return tuple(_parse_task_entry(row, defaults) for row in raw_tasks if isinstance(row, Mapping))
    raise ValueError(f"unsupported task manifest structure in {path}")


def load_tasks_file(path: Path) -> tuple[BenchTask, ...]:
    """Load `BenchTask` rows from a JSON manifest (`{"tasks": [...]}` or `[...]`) or JSONL file."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return ()
    if path.suffix.lower() == ".jsonl":
        return _load_jsonl_tasks(text)
    return _load_json_tasks(json.loads(text), path)
