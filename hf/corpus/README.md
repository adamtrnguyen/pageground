---
license: cc-by-4.0
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
pretty_name: PageGround Open Provenance Corpus (Alpha)
tags:
  - agentic-rag
  - provenance
  - retrieval
  - openenv
  - lancedb
configs:
  - config_name: documents
    data_files:
      - split: train
        path: data/documents.jsonl
  - config_name: pages
    data_files:
      - split: train
        path: data/pages.jsonl
  - config_name: chunks
    data_files:
      - split: train
        path: data/chunks.jsonl
---

# PageGround Open Provenance Corpus (`v0.1.0-alpha`)

> **Alpha Scaffold Notice:** This initial release locks the repository schema, SPDX open-license allowlist gate, and browsable CC-BY-4.0 smoke sample (`documents`, `pages`, `chunks`). The full ~500–1,500-document open corpus (OpenStax CC-BY textbooks, arXiv CC-BY ML systems papers, and pinned PyTorch/vLLM/Ray/Inspect AI/RFC snapshots + prebuilt LanceDB index) is being ingested next in [github.com/adamtrnguyen/pageground](https://github.com/adamtrnguyen/pageground).

Open-license multi-corpus long-document dataset structured for **two-phase Search → Deep-Read agentic RAG** (`search` over overlapping `chunks`, followed by `read_pages` / `read_section` / `read_toc` over verbatim `pages` and `sections`).

## Strict Open-License Composition

Every document passes `pageground_core.schema.validate_open_license()` before export (fail-closed SPDX allowlist — zero copyrighted textbooks or private documents):

| Corpus | Target Source Family | License | Structure |
|---|---|---|---|
| `books` | OpenStax / CC-BY technical textbooks | `CC-BY-4.0` | PDF sheet + printed folio + TOC + equations |
| `papers` | arXiv ML systems, IR, serving & RL papers | `CC-BY-4.0` | Verbatim pages + LaTeX math |
| `docs` | Pinned PyTorch, vLLM, Ray, Inspect AI & RFC snapshots | `Apache-2.0` / `BSD-3-Clause` / `IETF-RFC` | HTML section `#anchors` + snapshot SHA-256 |

## Tables

- `documents`: `document_id`, `corpus`, `title`, `license`, `source_url`, `year`, `page_count`, `has_toc`, `sha256`
- `pages`: `document_id`, `pdf_page`, `printed_page`, `text` (verbatim page text verified by `quote_found()`)
- `chunks`: `chunk_id`, `document_id`, `corpus`, `pdf_page`, `anchor`, `text` (1000-char / 150-char overlap)
