"""Pinned open-license corpus manifest loader, fail-closed SHA-256 download cache, and manifest source."""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import os
import re
import sys
import tempfile
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeVar

from pageground_core.corpus import CorpusSource
from pageground_core.schema import (
    CorpusKind,
    DocumentRecord,
    PageRecord,
    SectionRecord,
    validate_open_license,
)
from pageground_core.sources.common import FetchBytesFn, PlannedTarget, default_fetch_bytes
from pageground_core.sources.pdf_book import extract_pdf_pages_and_toc
from pageground_core.sources.pinned_docs import parse_html_sections

SourceKind = Literal["openstax", "arxiv", "docs"]
TierKind = Literal["smoke", "full"]
ProfileKind = Literal["smoke", "full"]

MANIFEST_SCHEMA_VERSION: Final[str] = "1"
_SOURCE_KINDS: Final[Mapping[str, SourceKind]] = {
    "openstax": "openstax",
    "arxiv": "arxiv",
    "docs": "docs",
}
_CORPUS_KINDS: Final[Mapping[str, CorpusKind]] = {
    "books": "books",
    "papers": "papers",
    "docs": "docs",
    "web": "web",
}
_TIER_KINDS: Final[Mapping[str, TierKind]] = {
    "smoke": "smoke",
    "full": "full",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ChecksumMismatchError(ValueError):
    """Raised fail-closed when downloaded, cached, or exported bytes do not match their expected SHA-256."""


def _validate_sha256(raw: str, *, label: str) -> str:
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""
    if not _SHA256_RE.match(cleaned):
        raise ValueError(f"{label}: expected 64-char lowercase hex sha256 or empty string, got {raw!r}")
    return cleaned


@dataclass(frozen=True)
class ManifestTarget:
    """One pinned open-license corpus document entry from `manifest.toml`."""

    target_id: str
    source_kind: SourceKind
    corpus: CorpusKind
    title: str
    spdx_license: str
    tier: TierKind
    url: str
    source_url: str
    year: int | None = None
    version: str = ""
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.target_id.strip() or not _SAFE_ID_RE.match(self.target_id.strip()):
            raise ValueError(f"invalid target_id {self.target_id!r}")
        if not self.title.strip():
            raise ValueError(f"target {self.target_id!r}: title must not be blank")
        if not self.url.strip():
            raise ValueError(f"target {self.target_id!r}: url must not be blank")
        validate_open_license(self.spdx_license, document_id=self.target_id)
        _validate_sha256(self.sha256, label=f"target {self.target_id!r}")

    @property
    def normalized_sha256(self) -> str:
        return self.sha256.strip().lower()

    @property
    def file_extension(self) -> str:
        return ".html" if self.source_kind == "docs" else ".pdf"

    def to_planned_target(self) -> PlannedTarget:
        suffix = f" ({self.version})" if self.version else ""
        return PlannedTarget(
            source=self.source_kind,
            target_id=self.target_id,
            title=f"{self.title}{suffix}",
            license=self.spdx_license,
            url=self.url,
        )


@dataclass(frozen=True)
class CorpusManifest:
    """Versioned, SPDX-validated corpus manifest with deterministic content digest."""

    schema_version: str
    manifest_id: str
    description: str
    targets: tuple[ManifestTarget, ...]
    sha256: str

    def select(
        self,
        *,
        profile: ProfileKind = "full",
        source: str = "all",
        limit: int | None = None,
    ) -> tuple[ManifestTarget, ...]:
        """Select targets matching PROFILE (`smoke` or `full`), SOURCE, and optional per-source LIMIT."""
        prof = profile.strip().lower()
        if prof not in {"smoke", "full"}:
            raise ValueError(f"profile must be 'smoke' or 'full', got {profile!r}")
        src = source.strip().lower()
        if src not in {"all", "openstax", "arxiv", "docs"}:
            raise ValueError(f"source must be one of: all, openstax, arxiv, docs (got {source!r})")
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")

        counts: dict[str, int] = {}
        selected: list[ManifestTarget] = []
        for target in self.targets:
            if prof == "smoke" and target.tier != "smoke":
                continue
            if src != "all" and target.source_kind != src:
                continue
            if limit is not None and counts.get(target.source_kind, 0) >= limit:
                continue
            selected.append(target)
            counts[target.source_kind] = counts.get(target.source_kind, 0) + 1
        return tuple(selected)


@dataclass(frozen=True)
class CachedFetchResult:
    """Result of fetching one manifest target through `DownloadCache`."""

    target_id: str
    url: str
    payload: bytes
    sha256: str
    bytes_len: int
    cache_hit: bool
    cache_path: Path
    checksum_locked: bool


def default_manifest_bytes() -> bytes:
    """Read the bundled `manifest.toml` bytes (works both from repo checkout and installed wheel)."""
    resource = importlib.resources.files("pageground_core.sources").joinpath("manifest.toml")
    return resource.read_bytes()


_EnumT = TypeVar("_EnumT")


def _parse_enum_field(
    raw: Mapping[str, object],
    key: str,
    mapping: Mapping[str, _EnumT],
    *,
    target_id: str,
    default: str = "",
) -> _EnumT:
    cleaned = str(raw.get(key) or default).strip().lower()
    if cleaned not in mapping:
        raise ValueError(f"target {target_id!r}: unsupported {key} {cleaned!r}")
    return mapping[cleaned]


def _parse_target_year(raw_year: object, target_id: str) -> int | None:
    if raw_year is None or raw_year == "":
        return None
    if isinstance(raw_year, int) and not isinstance(raw_year, bool):
        return raw_year
    raise ValueError(f"target {target_id!r}: year must be an integer, got {raw_year!r}")


def _parse_manifest_target(raw: Mapping[str, object]) -> ManifestTarget:
    target_id = str(raw.get("target_id") or "").strip()
    source_kind = _parse_enum_field(raw, "source_kind", _SOURCE_KINDS, target_id=target_id)
    corpus = _parse_enum_field(raw, "corpus", _CORPUS_KINDS, target_id=target_id)
    tier = _parse_enum_field(raw, "tier", _TIER_KINDS, target_id=target_id, default="full")
    year = _parse_target_year(raw.get("year"), target_id)
    url = str(raw.get("url") or "").strip()
    source_url = str(raw.get("source_url") or url).strip()
    spdx = validate_open_license(str(raw.get("spdx_license") or ""), document_id=target_id)
    sha = _validate_sha256(str(raw.get("sha256") or ""), label=f"target {target_id!r}")
    return ManifestTarget(
        target_id=target_id,
        source_kind=source_kind,
        corpus=corpus,
        title=str(raw.get("title") or "").strip(),
        spdx_license=spdx,
        tier=tier,
        url=url,
        source_url=source_url,
        year=year,
        version=str(raw.get("version") or "").strip(),
        sha256=sha,
    )


def load_corpus_manifest(path: Path | None = None) -> CorpusManifest:
    """Load and fail-closed SPDX/schema validate a TOML corpus manifest (bundled default when PATH is None)."""
    raw_bytes = path.read_bytes() if path is not None else default_manifest_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    schema_version = str(parsed.get("schema_version") or "").strip()
    if schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported manifest schema_version {schema_version!r} (expected {MANIFEST_SCHEMA_VERSION!r})"
        )
    manifest_id = str(parsed.get("manifest_id") or "").strip()
    if not manifest_id:
        raise ValueError("manifest_id must not be blank")
    description = str(parsed.get("description") or "").strip()
    raw_targets = parsed.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("manifest must declare a non-empty [[targets]] array")

    seen_ids: set[str] = set()
    targets: list[ManifestTarget] = []
    for item in raw_targets:
        if not isinstance(item, Mapping):
            raise ValueError("every [[targets]] entry must be a TOML table")
        target = _parse_manifest_target(item)
        if target.target_id in seen_ids:
            raise ValueError(f"duplicate target_id {target.target_id!r} in manifest")
        seen_ids.add(target.target_id)
        targets.append(target)

    return CorpusManifest(
        schema_version=schema_version,
        manifest_id=manifest_id,
        description=description,
        targets=tuple(targets),
        sha256=digest,
    )


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_locked_manifest_toml(manifest: CorpusManifest, checksums: Mapping[str, str]) -> str:
    """Render a deterministic checksum-locked TOML manifest from MANIFEST and verified CHECKSUMS."""
    lines: list[str] = [
        "# Checksum-locked open-license corpus manifest generated by `pageground-bench build-corpus`.",
        f"schema_version = {_toml_str(manifest.schema_version)}",
        f"manifest_id = {_toml_str(manifest.manifest_id)}",
        f"description = {_toml_str(manifest.description)}",
        "",
    ]
    for target in manifest.targets:
        sha = _validate_sha256(checksums.get(target.target_id, target.normalized_sha256), label=target.target_id)
        lines.extend(
            [
                "[[targets]]",
                f"target_id = {_toml_str(target.target_id)}",
                f"source_kind = {_toml_str(target.source_kind)}",
                f"corpus = {_toml_str(target.corpus)}",
                f"title = {_toml_str(target.title)}",
                f"spdx_license = {_toml_str(target.spdx_license)}",
                f"tier = {_toml_str(target.tier)}",
                f"url = {_toml_str(target.url)}",
                f"source_url = {_toml_str(target.source_url)}",
            ]
        )
        if target.year is not None:
            lines.append(f"year = {target.year}")
        if target.version:
            lines.append(f"version = {_toml_str(target.version)}")
        lines.extend((f"sha256 = {_toml_str(sha)}", ""))
    return "\n".join(lines)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{dest.name}.", dir=dest.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(data)
    try:
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class DownloadCache:
    """Idempotent local file cache with strict fail-closed SHA-256 verification."""

    def __init__(self, cache_dir: Path, *, fetch_bytes: FetchBytesFn | None = None) -> None:
        self._cache_dir = cache_dir
        self._fetch_bytes: FetchBytesFn = fetch_bytes or default_fetch_bytes

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def path_for(self, target: ManifestTarget) -> Path:
        return self._cache_dir / target.source_kind / f"{target.target_id}{target.file_extension}"

    def meta_path_for(self, target: ManifestTarget) -> Path:
        return self._cache_dir / target.source_kind / f"{target.target_id}.meta.json"

    def _read_cached_url(self, target: ManifestTarget) -> str | None:
        meta_path = self.meta_path_for(target)
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return str(meta.get("url")) if isinstance(meta, Mapping) and meta.get("url") else None

    def get(self, target: ManifestTarget) -> CachedFetchResult:
        """Return cached bytes when valid, or download, verify optional `sha256`, and atomically cache."""
        dest = self.path_for(target)
        expected_sha = target.normalized_sha256
        cached_url = self._read_cached_url(target)

        if dest.is_file() and (cached_url is None or cached_url == target.url):
            payload = dest.read_bytes()
            actual_sha = hashlib.sha256(payload).hexdigest()
            if expected_sha and actual_sha != expected_sha:
                raise ChecksumMismatchError(
                    f"cached target {target.target_id!r} ({dest}): expected sha256 {expected_sha}, got {actual_sha}"
                )
            return CachedFetchResult(
                target_id=target.target_id,
                url=target.url,
                payload=payload,
                sha256=actual_sha,
                bytes_len=len(payload),
                cache_hit=True,
                cache_path=dest,
                checksum_locked=bool(expected_sha),
            )

        payload = self._fetch_bytes(target.url)
        actual_sha = hashlib.sha256(payload).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            raise ChecksumMismatchError(
                f"fetched target {target.target_id!r} ({target.url}): expected sha256 {expected_sha}, got {actual_sha}"
            )
        _atomic_write_bytes(dest, payload)
        meta_payload = (
            json.dumps(
                {
                    "target_id": target.target_id,
                    "source_kind": target.source_kind,
                    "url": target.url,
                    "sha256": actual_sha,
                    "bytes": len(payload),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        _atomic_write_bytes(self.meta_path_for(target), meta_payload)
        return CachedFetchResult(
            target_id=target.target_id,
            url=target.url,
            payload=payload,
            sha256=actual_sha,
            bytes_len=len(payload),
            cache_hit=False,
            cache_path=dest,
            checksum_locked=bool(expected_sha),
        )


_PARALLEL_MIN_BYTES: Final[int] = 512_000
_DEFAULT_MAX_WORKERS: Final[int] = 6


def _extract_manifest_payload(
    target: ManifestTarget,
    payload: bytes,
    sha256: str,
) -> tuple[DocumentRecord, tuple[PageRecord, ...], tuple[SectionRecord, ...]]:
    spdx = validate_open_license(target.spdx_license, document_id=target.target_id)
    if target.source_kind == "docs":
        html = payload.decode("utf-8", errors="replace")
        parsed = parse_html_sections(html, document_id=target.target_id, fallback_title=target.title)
        doc = DocumentRecord(
            document_id=target.target_id,
            corpus=target.corpus,
            title=target.title,
            license=spdx,
            source_url=target.source_url,
            year=target.year,
            page_count=max(1, len(parsed.pages)),
            has_toc=bool(parsed.sections),
            sha256=sha256,
        )
        return doc, parsed.pages, parsed.sections

    extracted = extract_pdf_pages_and_toc(payload, target.target_id, sha256=sha256)
    doc = DocumentRecord(
        document_id=target.target_id,
        corpus=target.corpus,
        title=target.title,
        license=spdx,
        source_url=target.source_url,
        year=target.year,
        page_count=extracted.page_count,
        has_toc=extracted.has_toc,
        sha256=sha256,
    )
    return doc, extracted.pages, extracted.sections


def _extract_manifest_from_path(
    target: ManifestTarget,
    cache_path: Path,
    sha256: str,
) -> tuple[DocumentRecord, tuple[PageRecord, ...], tuple[SectionRecord, ...]]:
    return _extract_manifest_payload(target, cache_path.read_bytes(), sha256)


def _main_module_is_spawnable() -> bool:
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return isinstance(main_file, str) and bool(main_file) and main_file != "<stdin>"


def _resolve_worker_count(item_count: int, total_bytes: int, max_workers: int | None) -> int:
    if item_count <= 1 or not _main_module_is_spawnable():
        return 1
    if max_workers is not None:
        return max(1, min(max_workers, item_count))
    if total_bytes < _PARALLEL_MIN_BYTES:
        return 1
    cpu = os.cpu_count() or 1
    return max(1, min(item_count, cpu, _DEFAULT_MAX_WORKERS))


class ManifestCorpusSource(CorpusSource):
    """Manifest-driven `CorpusSource` reading pinned targets through `DownloadCache`."""

    def __init__(
        self,
        source_kind: SourceKind,
        targets: Sequence[ManifestTarget],
        cache: DownloadCache,
        *,
        max_workers: int | None = None,
    ) -> None:
        self._source_kind = source_kind
        self._targets = tuple(targets)
        self._cache = cache
        self._max_workers = max_workers
        self.fetch_receipts: list[dict[str, object]] = []
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def source_name(self) -> str:
        return self._source_kind

    def planned_targets(self) -> tuple[PlannedTarget, ...]:
        return tuple(t.to_planned_target() for t in self._targets)

    def _fetch_all_targets(self) -> list[tuple[ManifestTarget, CachedFetchResult]]:
        self.fetch_receipts = []
        self.cache_hits = 0
        self.cache_misses = 0
        fetched_items: list[tuple[ManifestTarget, CachedFetchResult]] = []
        for target in self._targets:
            spdx = validate_open_license(target.spdx_license, document_id=target.target_id)
            fetched = self._cache.get(target)
            if fetched.cache_hit:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
            self.fetch_receipts.append(
                {
                    "target_id": target.target_id,
                    "source_kind": target.source_kind,
                    "corpus": target.corpus,
                    "title": target.title,
                    "spdx_license": spdx,
                    "tier": target.tier,
                    "version": target.version,
                    "year": target.year,
                    "url": target.url,
                    "source_url": target.source_url,
                    "sha256": fetched.sha256,
                    "bytes": fetched.bytes_len,
                    "checksum_locked": fetched.checksum_locked,
                }
            )
            fetched_items.append((target, fetched))
        return fetched_items

    def iter_documents(self) -> Iterable[tuple[DocumentRecord, Sequence[PageRecord], Sequence[SectionRecord]]]:
        fetched_items = self._fetch_all_targets()
        total_bytes = sum(fetched.bytes_len for _, fetched in fetched_items)
        workers = _resolve_worker_count(len(fetched_items), total_bytes, self._max_workers)
        if workers <= 1:
            for target, fetched in fetched_items:
                yield _extract_manifest_payload(target, fetched.payload, fetched.sha256)
            return
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_extract_manifest_from_path, target, fetched.cache_path, fetched.sha256)
                for target, fetched in fetched_items
            ]
            for fut in futures:
                yield fut.result()
