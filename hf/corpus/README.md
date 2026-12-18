---
license: cc-by-4.0
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
pretty_name: PageGround Open Provenance Corpus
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
        path: documents/*.parquet
  - config_name: pages
    data_files:
      - split: train
        path: pages/*.parquet
  - config_name: sections
    data_files:
      - split: train
        path: sections/*.parquet
  - config_name: chunks
    data_files:
      - split: train
        path: chunks/*.parquet
---

# PageGround Open Provenance Corpus

Open-license multi-corpus long-document dataset structured for **two-phase Search → Deep-Read agentic RAG** (`search` over overlapping `chunks`, followed by `read_pages` / `read_section` / `read_toc` over verbatim `pages` and `sections`).

## Strict Open-License Composition

Every document passes `pageground_core.schema.validate_open_license()` before export (fail-closed SPDX allowlist — zero copyrighted textbooks or private documents):

| Corpus | Source Family | License | Structure |
|---|---|---|---|
| `books` | OpenStax / CC-BY technical textbooks | `CC-BY-4.0` | PDF sheet + printed folio + TOC + equations |
| `papers` | arXiv ML systems, IR, serving & RL papers | `CC-BY-4.0` | Verbatim pages + LaTeX math |
| `docs` | Pinned PyTorch, vLLM, Ray, Inspect AI & RFC snapshots | `Apache-2.0` / `BSD-3-Clause` / `IETF-RFC` | HTML section `#anchors` + snapshot SHA-256 |

## Tables

- `documents`: `document_id`, `corpus`, `title`, `license`, `source_url`, `year`, `page_count`, `has_toc`, `sha256`
- `pages`: `document_id`, `pdf_page`, `printed_page`, `text` (verbatim page text verified by `quote_found()`)
- `sections`: `document_id`, `anchor`, `heading`, `level`, `text`
- `chunks`: `chunk_id`, `document_id`, `corpus`, `pdf_page`, `anchor`, `text` (1000-char / 150-char overlap)
