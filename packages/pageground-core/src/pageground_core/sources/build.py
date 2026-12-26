"""Deterministic 1-command corpus rebuild pipeline from pinned `manifest.toml` to Parquet + `build_manifest.json`."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pageground_core.corpus import (
    build_lancedb_index,
    export_corpus_bundle,
    export_corpus_parquet,
)
from pageground_core.sources.common import FetchBytesFn
from pageground_core.sources.manifest import (
    CorpusManifest,
    DownloadCache,
    ManifestCorpusSource,
    ManifestTarget,
    ProfileKind,
    SourceKind,
    load_corpus_manifest,
    render_locked_manifest_toml,
)

OutputFormat = Literal["parquet", "jsonl"]
_ARTIFACT_TABLES: tuple[str, ...] = ("documents", "pages", "sections", "chunks")
_SOURCE_ORDER: tuple[SourceKind, ...] = ("openstax", "arxiv", "docs")


@dataclass(frozen=True)
class CorpusBuildReceipt:
    """Structured summary returned by `build_corpus_from_manifest`."""

    manifest_id: str
    profile: ProfileKind
    output_format: OutputFormat
    out_dir: Path
    cache_dir: Path
    build_manifest_path: Path
    input_manifest_sha256: str
    build_sha256: str
    counts: Mapping[str, int]
    license_counts: Mapping[str, int]
    cache_hits: int
    cache_misses: int
    lancedb_index: Mapping[str, object]
    locked_manifest_path: Path | None = None


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def collect_tool_versions() -> dict[str, str]:
    """Record deterministic tool versions embedded in `build_manifest.json`."""
    return {
        "beautifulsoup4": _pkg_version("beautifulsoup4"),
        "lancedb": _pkg_version("lancedb"),
        "pageground_core": _pkg_version("pageground-core"),
        "pyarrow": _pkg_version("pyarrow"),
        "pymupdf": _pkg_version("pymupdf"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }


def _hash_exported_files(out_dir: Path, output_format: OutputFormat) -> dict[str, dict[str, object]]:
    if output_format == "parquet":
        manifest_path = out_dir / "manifest.json"
        if manifest_path.is_file():
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = raw_manifest.get("files") if isinstance(raw_manifest, Mapping) else None
            if isinstance(files, Mapping) and all(f"{t}.parquet" in files for t in _ARTIFACT_TABLES):
                return {f"{t}.parquet": dict(files[f"{t}.parquet"]) for t in _ARTIFACT_TABLES}
    ext = ".parquet" if output_format == "parquet" else ".jsonl"
    digests: dict[str, dict[str, object]] = {}
    for table in _ARTIFACT_TABLES:
        filename = f"{table}{ext}"
        target = out_dir / filename
        raw = target.read_bytes()
        digests[filename] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
    return digests


def _collect_source_receipts(
    corpus_sources: list[ManifestCorpusSource],
) -> tuple[list[dict[str, object]], dict[str, int], dict[str, str], int, int]:
    all_receipts: list[dict[str, object]] = []
    cache_hits = 0
    cache_misses = 0
    license_counts: Counter[str] = Counter()
    checksums_by_id: dict[str, str] = {}
    for src in corpus_sources:
        cache_hits += src.cache_hits
        cache_misses += src.cache_misses
        for item in src.fetch_receipts:
            all_receipts.append(item)
            license_counts[str(item["spdx_license"])] += 1
            checksums_by_id[str(item["target_id"])] = str(item["sha256"])
    all_receipts.sort(key=lambda r: str(r["target_id"]))
    return all_receipts, dict(sorted(license_counts.items())), checksums_by_id, cache_hits, cache_misses


def _resolve_lancedb_status(
    *,
    build_index: bool,
    output_format: OutputFormat,
    out_dir: Path,
    lancedb_module: Any | None,
) -> dict[str, object]:
    if not build_index:
        return {
            "built": False,
            "reason": "omitted (pass --build-index with optional lancedb extra)",
        }
    if output_format != "parquet":
        raise ValueError("--build-index requires --format parquet")
    return build_lancedb_index(out_dir, out_dir / "index.lance", lancedb_module=lancedb_module)


def build_corpus_from_manifest(
    *,
    manifest: CorpusManifest | None = None,
    manifest_path: Path | None = None,
    profile: ProfileKind = "full",
    source: str = "all",
    limit: int | None = None,
    out_dir: Path = Path("build/pageground-corpus"),
    cache_dir: Path = Path(".cache/pageground-corpus"),
    output_format: OutputFormat = "parquet",
    build_index: bool = False,
    lock_checksums: bool = False,
    chunk_chars: int = 1000,
    overlap_chars: int = 150,
    max_workers: int | None = None,
    fetch_bytes: FetchBytesFn | None = None,
    lancedb_module: Any | None = None,
) -> CorpusBuildReceipt:
    """Deterministically rebuild `pageground-corpus` from a pinned manifest with caching & SHA-256 receipts."""
    if output_format not in {"parquet", "jsonl"}:
        raise ValueError(f"output_format must be 'parquet' or 'jsonl', got {output_format!r}")

    loaded = manifest if manifest is not None else load_corpus_manifest(manifest_path)
    selected = loaded.select(profile=profile, source=source, limit=limit)
    cache = DownloadCache(cache_dir, fetch_bytes=fetch_bytes)

    grouped: dict[SourceKind, list[ManifestTarget]] = {}
    for target in selected:
        grouped.setdefault(target.source_kind, []).append(target)

    corpus_sources: list[ManifestCorpusSource] = [
        ManifestCorpusSource(kind, grouped[kind], cache, max_workers=max_workers)
        for kind in _SOURCE_ORDER
        if kind in grouped
    ]

    exporter = export_corpus_parquet if output_format == "parquet" else export_corpus_bundle
    counts = exporter(corpus_sources, out_dir, chunk_chars=chunk_chars, overlap_chars=overlap_chars)

    all_receipts, ordered_licenses, checksums_by_id, cache_hits, cache_misses = _collect_source_receipts(corpus_sources)
    file_digests = _hash_exported_files(out_dir, output_format)
    lancedb_status = _resolve_lancedb_status(
        build_index=build_index,
        output_format=output_format,
        out_dir=out_dir,
        lancedb_module=lancedb_module,
    )

    locked_path: Path | None = None
    if lock_checksums:
        locked_path = out_dir / "corpus_manifest.lock.toml"
        locked_path.write_text(render_locked_manifest_toml(loaded, checksums_by_id), encoding="utf-8")

    manifest_body: dict[str, object] = {
        "schema_version": loaded.schema_version,
        "manifest_id": loaded.manifest_id,
        "profile": profile,
        "source_filter": source,
        "input_manifest_sha256": loaded.sha256,
        "format": output_format,
        "counts": counts,
        "license_counts": ordered_licenses,
        "files": file_digests,
        "targets": all_receipts,
        "tool_versions": collect_tool_versions(),
        "lancedb_index": {
            "built": bool(lancedb_status.get("built", False)),
            **(
                {"tables": lancedb_status["tables"], "fts_index": lancedb_status["fts_index"]}
                if lancedb_status.get("built")
                else {"reason": lancedb_status.get("reason", "")}
            ),
        },
    }
    build_sha = hashlib.sha256(json.dumps(manifest_body, sort_keys=True).encode("utf-8")).hexdigest()
    full_manifest = {**manifest_body, "build_sha256": build_sha}
    build_manifest_path = out_dir / "build_manifest.json"
    build_manifest_path.write_text(json.dumps(full_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return CorpusBuildReceipt(
        manifest_id=loaded.manifest_id,
        profile=profile,
        output_format=output_format,
        out_dir=out_dir,
        cache_dir=cache_dir,
        build_manifest_path=build_manifest_path,
        input_manifest_sha256=loaded.sha256,
        build_sha256=build_sha,
        counts=counts,
        license_counts=ordered_licenses,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        lancedb_index=lancedb_status,
        locked_manifest_path=locked_path,
    )
