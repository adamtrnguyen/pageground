"""Version-pinned HTML technical docs & IETF RFC `CorpusSource` preserving `#anchor` sections."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Final

from pageground_core.corpus import CorpusSource
from pageground_core.schema import DocumentRecord, PageRecord, SectionRecord, validate_open_license
from pageground_core.sources.common import FetchTextFn, PlannedTarget, default_fetch_text

_HEADING_TAGS: Final[frozenset[str]] = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_PERMALINK_GLYPHS: Final[str] = "¶#§"


@dataclass(frozen=True)
class PinnedDocSpec:
    """One version-pinned open-license HTML documentation page or IETF RFC."""

    document_id: str
    title: str
    url: str
    license: str
    version: str
    year: int | None = None

    def __post_init__(self) -> None:
        validate_open_license(self.license, document_id=self.document_id)


@dataclass(frozen=True)
class ParsedHtmlDoc:
    """Section-anchored text and synthetic page records extracted from one HTML document."""

    pages: tuple[PageRecord, ...]
    sections: tuple[SectionRecord, ...]
    sha256: str


DEFAULT_PINNED_DOCS: Final[tuple[PinnedDocSpec, ...]] = (
    PinnedDocSpec(
        document_id="pytorch-2.6-cuda-semantics",
        title="PyTorch 2.6 CUDA Semantics",
        url="https://pytorch.org/docs/2.6/notes/cuda.html",
        license="BSD-3-Clause",
        version="2.6",
        year=2025,
    ),
    PinnedDocSpec(
        document_id="vllm-0.7.3-prefix-caching",
        title="vLLM v0.7.3 Automatic Prefix Caching",
        url="https://docs.vllm.ai/en/v0.7.3/features/automatic_prefix_caching.html",
        license="Apache-2.0",
        version="v0.7.3",
        year=2025,
    ),
    PinnedDocSpec(
        document_id="ray-2.43.0-serve-architecture",
        title="Ray 2.43.0 Serve Architecture",
        url="https://docs.ray.io/en/releases-2.43.0/serve/architecture.html",
        license="Apache-2.0",
        version="2.43.0",
        year=2025,
    ),
    PinnedDocSpec(
        document_id="inspect-ai-scorers",
        title="Inspect AI Scorers Documentation",
        url="https://inspect.aisi.org.uk/scorers.html",
        license="MIT",
        version="0.3",
        year=2025,
    ),
    PinnedDocSpec(
        document_id="lancedb-vector-search",
        title="LanceDB Vector Search Concepts",
        url="https://lancedb.github.io/lancedb/concepts/vector_search/",
        license="Apache-2.0",
        version="0.21",
        year=2025,
    ),
    PinnedDocSpec(
        document_id="ietf-rfc-9110",
        title="IETF RFC 9110: HTTP Semantics",
        url="https://www.rfc-editor.org/rfc/rfc9110.html",
        license="IETF-RFC",
        version="RFC9110",
        year=2022,
    ),
)


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug or "section"


def _anchor_from_links(heading: Any) -> str | None:
    for link in heading.find_all("a"):
        href = str(link.get("href") or "").strip()
        if href.startswith("#") and len(href) > 1:
            return href[1:]
        link_id = link.get("id") or link.get("name")
        if link_id:
            return str(link_id).strip()
    return None


def _anchor_from_surroundings(heading: Any) -> str | None:
    parent = heading.parent
    if (
        parent is not None
        and parent.name in {"section", "div"}
        and parent.get("id")
        and parent.find(_HEADING_TAGS) is heading
    ):
        return str(parent["id"]).strip()
    prev = heading.find_previous_sibling()
    if prev is not None and prev.name == "a":
        prev_id = prev.get("id") or prev.get("name")
        if prev_id:
            return str(prev_id).strip()
    return None


def _extract_heading_anchor(heading: Any) -> str | None:
    own_id = heading.get("id")
    if own_id:
        return str(own_id).strip()
    return _anchor_from_links(heading) or _anchor_from_surroundings(heading)


def _clean_heading_text(heading: Any) -> str:
    # Exclude permalink anchor symbols (e.g., Sphinx `¶`) without mutating parent anchors before lookup.
    parts: list[str] = []
    for child in heading.children:
        if getattr(child, "name", None) == "a":
            classes = child.get("class") or []
            if any(cls in {"headerlink", "anchor-link", "pilcrow"} for cls in classes):
                continue
        text = child.get_text(" ", strip=True) if hasattr(child, "get_text") else str(child)
        cleaned = text.strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(" ".join(parts).split()).rstrip(_PERMALINK_GLYPHS).strip()


def _dedupe_anchor(raw_anchor: str, seen: dict[str, int]) -> str:
    count = seen.get(raw_anchor, 0) + 1
    seen[raw_anchor] = count
    return raw_anchor if count == 1 else f"{raw_anchor}-{count}"


def _collect_heading_metadata(headings: Sequence[Any]) -> list[tuple[str, str, int]]:
    seen_anchors: dict[str, int] = {}
    heading_meta: list[tuple[str, str, int]] = []
    for h in headings:
        title = _clean_heading_text(h)
        raw_anchor = _extract_heading_anchor(h) or _slugify(title)
        anchor = _dedupe_anchor(raw_anchor, seen_anchors)
        level = int(str(h.name)[1])
        heading_meta.append((anchor, title or anchor, level))
    return heading_meta


def _collect_body_buffers(root: Any, heading_index: dict[int, int], count: int) -> list[list[str]]:
    from bs4 import NavigableString

    active_idx = -1
    buffers: list[list[str]] = [[] for _ in range(count)]
    for node in root.descendants:
        node_id = id(node)
        if node_id in heading_index:
            active_idx = heading_index[node_id]
            continue
        if active_idx < 0 or not isinstance(node, NavigableString):
            continue
        if any(id(parent) in heading_index for parent in node.parents):
            continue
        piece = " ".join(str(node).split())
        if piece:
            buffers[active_idx].append(piece)
    return buffers


def _extract_section_blocks(root: Any) -> list[tuple[str, str, int, str]]:
    """Walk DOM headings in order and collect body text belonging to each heading."""
    headings = list(root.find_all(_HEADING_TAGS))
    if not headings:
        return []
    heading_meta = _collect_heading_metadata(headings)
    heading_index = {id(h): idx for idx, h in enumerate(headings)}
    buffers = _collect_body_buffers(root, heading_index, len(headings))
    return [
        (anchor, title, level, " ".join(pieces).strip())
        for (anchor, title, level), pieces in zip(heading_meta, buffers, strict=True)
    ]


def parse_html_sections(html: str, *, document_id: str, fallback_title: str = "") -> ParsedHtmlDoc:
    """Parse HTML into anchor-preserving `SectionRecord`s and synthetic `PageRecord`s with SHA-256."""
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` (`beautifulsoup4`) to parse HTML documentation.") from exc

    digest = hashlib.sha256(html.encode("utf-8")).hexdigest()
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one("main, article, [role='main'], #main-content, .document") or soup.body or soup
    for unwanted in root.select("script, style, nav, footer, header, aside, noscript, button, [hidden]"):
        unwanted.decompose()

    blocks = _extract_section_blocks(root)
    if not blocks:
        body_text = " ".join(root.get_text(" ", strip=True).split())
        if not body_text:
            return ParsedHtmlDoc(pages=(), sections=(), sha256=digest)
        title = fallback_title or document_id
        sec = SectionRecord(document_id=document_id, anchor="document", heading=title, level=1, text=body_text)
        page = PageRecord(document_id=document_id, pdf_page=1, text=f"{title}\n\n{body_text}", printed_page="#document")
        return ParsedHtmlDoc(pages=(page,), sections=(sec,), sha256=digest)

    sections: list[SectionRecord] = []
    pages: list[PageRecord] = []
    for idx, (anchor, heading, level, body) in enumerate(blocks, start=1):
        sections.append(SectionRecord(document_id=document_id, anchor=anchor, heading=heading, level=level, text=body))
        page_text = f"{heading}\n\n{body}" if body else heading
        pages.append(PageRecord(document_id=document_id, pdf_page=idx, text=page_text, printed_page=f"#{anchor}"))
    return ParsedHtmlDoc(pages=tuple(pages), sections=tuple(sections), sha256=digest)


class PinnedDocsSource(CorpusSource):
    """Fetch version-pinned open-license technical HTML docs and IETF RFCs into section & page records."""

    def __init__(
        self,
        specs: Sequence[PinnedDocSpec] = DEFAULT_PINNED_DOCS,
        *,
        limit: int | None = None,
        fetch_text: FetchTextFn | None = None,
    ) -> None:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        self._specs = tuple(specs[:limit] if limit is not None else specs)
        self._fetch_text: FetchTextFn = fetch_text or default_fetch_text

    @property
    def source_name(self) -> str:
        return "docs"

    def planned_targets(self) -> tuple[PlannedTarget, ...]:
        """Return planned version-pinned doc targets without performing network I/O."""
        return tuple(
            PlannedTarget(
                source=self.source_name,
                target_id=spec.document_id,
                title=f"{spec.title} ({spec.version})",
                license=spec.license,
                url=spec.url,
            )
            for spec in self._specs
        )

    def iter_documents(self) -> Iterable[tuple[DocumentRecord, Sequence[PageRecord], Sequence[SectionRecord]]]:
        for spec in self._specs:
            spdx = validate_open_license(spec.license, document_id=spec.document_id)
            html = self._fetch_text(spec.url)
            parsed = parse_html_sections(html, document_id=spec.document_id, fallback_title=spec.title)
            doc = DocumentRecord(
                document_id=spec.document_id,
                corpus="docs",
                title=spec.title,
                license=spdx,
                source_url=spec.url,
                year=spec.year,
                page_count=max(1, len(parsed.pages)),
                has_toc=bool(parsed.sections),
                sha256=parsed.sha256,
            )
            yield doc, parsed.pages, parsed.sections
