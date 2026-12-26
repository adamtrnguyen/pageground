"""Read-only FastAPI retrieval and model serving API for `pageground-serve`."""

from __future__ import annotations

import functools
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer

from pageground_serve.config import CorpusRegistry, ServeSettings

if TYPE_CHECKING:
    from fastapi import FastAPI

    from pageground_serve.store import Embedder, LanceDBBackend, Reranker

MAX_EMBED_BATCH = 32
MAX_PAIR_BATCH = 100
MAX_QUERIES_PER_BATCH = 5
MAX_K = 100
MAX_TEXT_CHARS = 8000


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be blank")
    return value


@functools.cache
def _request_schemas() -> tuple[type[Any], type[Any], type[Any], type[Any]]:
    from pydantic import AfterValidator, BaseModel, ConfigDict, Field

    text_type = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS), AfterValidator(_nonblank)]
    pair_type = Annotated[list[text_type], Field(min_length=2, max_length=2)]

    class _StrictRequest(BaseModel):
        model_config = ConfigDict(strict=True, extra="forbid")

    class QueryItem(_StrictRequest):
        question: text_type
        terms: str = Field(default="", max_length=MAX_TEXT_CHARS)

    class QueryRequest(_StrictRequest):
        corpus: text_type
        queries: list[QueryItem] = Field(min_length=1, max_length=MAX_QUERIES_PER_BATCH)
        k: int = Field(default=5, ge=1, le=MAX_K)
        document_id: text_type | None = None
        rerank: bool = True

    class ReadPageRequest(_StrictRequest):
        corpus: text_type
        document_id: text_type
        pdf_page: int = Field(ge=1)

    class EmbeddingsRequest(_StrictRequest):
        texts: list[text_type] = Field(min_length=1, max_length=MAX_EMBED_BATCH)
        input_type: Literal["query", "document"] = "query"

    class ScorePairsRequest(_StrictRequest):
        pairs: list[pair_type] = Field(min_length=1, max_length=MAX_PAIR_BATCH)

    ns = {"text_type": text_type, "pair_type": pair_type, "QueryItem": QueryItem}
    for model in (QueryItem, QueryRequest, ReadPageRequest, EmbeddingsRequest, ScorePairsRequest):
        model.model_rebuild(_types_namespace=ns)

    return QueryRequest, ReadPageRequest, EmbeddingsRequest, ScorePairsRequest


@dataclass
class ServingRuntime:
    """In-process serving state shared across all HTTP routes behind a single inference lock."""

    settings: ServeSettings
    registry: CorpusRegistry
    backends: dict[str, LanceDBBackend]
    embedder: Embedder
    reranker: Reranker | None = None
    model_lock: threading.Lock = field(default_factory=threading.Lock)
    started_at: float = field(default_factory=time.time)
    commit: str = "dev"

    def health_payload(self) -> dict[str, object]:
        return {
            "status": "healthy",
            "service": self.settings.service_name,
            "version": {
                "commit": self.commit,
                "started_at": self.started_at,
            },
            "capabilities": ["model_api", "query", "read_page", "abstention"],
            "corpora": sorted(self.backends),
            "readable": [name for name in self.registry.readable_names() if name in self.backends],
            "embed_model": self.embedder.space().model_id,
            "rerank_model": self.reranker.model_id() if self.reranker is not None else None,
            "device": self.settings.device,
            "idle_timeout_s": self.settings.idle_timeout_s,
        }


def _register_strict_post(
    app: FastAPI,
    path: str,
    schema: type[Any],
    handler: Callable[[Any], dict[str, object]],
) -> None:
    from fastapi import Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import JSONResponse

    async def endpoint(request: Request) -> JSONResponse:
        try:
            raw = await request.json()
            body = schema.model_validate(raw)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        try:
            result = await run_in_threadpool(handler, body)
        except KeyError as exc:
            return JSONResponse({"error": str(exc.args[0])}, status_code=404)
        except LookupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except NotImplementedError as exc:
            return JSONResponse({"error": str(exc)}, status_code=501)
        return JSONResponse(result)

    endpoint.__annotations__ = {"request": Request, "return": JSONResponse}
    app.add_api_route(path, endpoint, methods=["POST"])


def create_app(runtime: ServingRuntime) -> FastAPI:
    """Create a read-only FastAPI application exposing retrieval and model endpoints."""
    from fastapi import FastAPI

    query_schema, read_page_schema, embeddings_schema, score_pairs_schema = _request_schemas()
    app = FastAPI(title=runtime.settings.service_name, version="0.1.0")

    @app.get("/healthcheck")
    def healthcheck() -> dict[str, object]:
        return runtime.health_payload()

    def _query(body: Any) -> dict[str, object]:
        backend = runtime.backends.get(body.corpus)
        if backend is None:
            raise KeyError(f"corpus {body.corpus!r} is not available")
        with runtime.model_lock:
            results = [
                backend.search(
                    item.question,
                    terms=item.terms,
                    document_id=body.document_id,
                    k=body.k,
                    rerank=body.rerank,
                ).to_dict()
                for item in body.queries
            ]
        return {"corpus": body.corpus, "results": results}

    def _read_page(body: Any) -> dict[str, object]:
        backend = runtime.backends.get(body.corpus)
        if backend is None:
            raise KeyError(f"corpus {body.corpus!r} is not available")
        page = backend.read_page(body.document_id, body.pdf_page)
        if page is None:
            raise LookupError(f"page {body.pdf_page} not found for document {body.document_id!r} in {body.corpus!r}")
        return page.to_dict()

    def _embeddings(body: Any) -> dict[str, object]:
        with runtime.model_lock:
            vectors = runtime.embedder.encode(body.texts, is_query=body.input_type == "query")
        return {
            "embedding_space": runtime.embedder.space().to_dict(),
            "vectors": vectors,
        }

    def _score_pairs(body: Any) -> dict[str, object]:
        if runtime.reranker is None:
            raise NotImplementedError("reranker is not enabled on this server")
        pairs = [(pair[0], pair[1]) for pair in body.pairs]
        with runtime.model_lock:
            scores = runtime.reranker.score_pairs(pairs)
        return {
            "model_id": runtime.reranker.model_id(),
            "scores": scores,
        }

    _register_strict_post(app, "/query", query_schema, _query)
    _register_strict_post(app, "/read_page", read_page_schema, _read_page)
    _register_strict_post(app, "/embeddings", embeddings_schema, _embeddings)
    _register_strict_post(app, "/score-pairs", score_pairs_schema, _score_pairs)

    return app


cli = typer.Typer(help="PageGround generic hybrid retrieval and model serving server.")


@cli.command("info")
def info_cmd() -> None:
    """Print resolved `PAGEGROUND_SERVE_*` configuration without starting a server."""
    settings = ServeSettings.from_env()
    typer.echo(
        f"service={settings.service_name} host={settings.host} port={settings.port} "
        f"device={settings.device} embed_model={settings.embed_model} rerank_model={settings.rerank_model}"
    )


@cli.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    port: int = typer.Option(8300, help="TCP port."),
    bundle_path: str = typer.Option("", help="Optional sample CorpusBundle JSON path."),
) -> None:  # pragma: no cover - long-running uvicorn server entrypoint
    """Launch an HTTP serving process over a bundled open-license sample corpus."""
    import uvicorn

    from pageground_core.schema import load_sample_bundle
    from pageground_serve.config import CorpusSpec
    from pageground_serve.store import Embedder, EmbeddingSpace, InMemoryCorpusStore, LanceDBBackend

    resolved_path = (
        Path(bundle_path)
        if bundle_path
        else Path(
            os.environ.get(
                "PAGEGROUND_DATA_PATH",
                str(Path(__file__).resolve().parents[4] / "data" / "sample" / "mini_corpus.json"),
            )
        )
    )

    class _HashEmbedder(Embedder):
        def space(self) -> EmbeddingSpace:
            return EmbeddingSpace(model_id="pageground/hash-demo-16d", dim=16, normalize=True)

        def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
            del is_query
            out: list[list[float]] = []
            for text in texts:
                vec = [0.0] * 16
                for idx, ch in enumerate(text.lower().encode("utf-8")):
                    vec[(ch + idx) % 16] += 1.0
                norm = sum(v * v for v in vec) ** 0.5 or 1.0
                out.append([v / norm for v in vec])
            return out

    bundle = load_sample_bundle(resolved_path)
    embedder = _HashEmbedder()
    spec = CorpusSpec(name="sample", db_path=":memory:", description="Bundled open-license sample corpus")
    settings = ServeSettings(host=host, port=port, corpora=(spec,))
    store = InMemoryCorpusStore.from_bundle(bundle, corpus="sample", embedder=embedder)
    backend = LanceDBBackend(store=store, embedder=embedder, reranker=None)
    runtime = ServingRuntime(
        settings=settings,
        registry=settings.registry(),
        backends={"sample": backend},
        embedder=embedder,
        reranker=None,
    )
    uvicorn.run(create_app(runtime), host=host, port=port)


def main() -> None:
    cli()
