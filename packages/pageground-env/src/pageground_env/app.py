"""FastAPI HTTP server and CLI for PageGround OpenEnv (Docker, Apptainer, and HF Spaces :7860)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import typer
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pageground_core.corpus import load_parquet_corpus
from pageground_core.schema import CorpusBundle, WebTierDoc, load_sample_bundle, load_tasks_file
from pageground_env.env import EnvAction, PageGroundOpenEnv
from pageground_env.retrieval import (
    BM25MemoryBackend,
    ParquetCorpusBackend,
    RetrievalBackend,
    open_corpus_backend,
)

cli = typer.Typer(help="Serve the PageGround OpenEnv FastAPI server.")


class ResetRequest(BaseModel):
    task_id: str | None = None
    episode_id: str | None = None
    share_write_through: bool = True


class StepRequest(BaseModel):
    episode_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


def default_data_path() -> Path:
    env_path = os.environ.get("PAGEGROUND_DATA_PATH")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[4] / "data" / "sample" / "mini_corpus.json"


def _resolve_bundle_and_backend(
    bundle: CorpusBundle | None,
    backend: RetrievalBackend | None,
    corpus_dir: Path | None,
    tasks_path: Path | None,
) -> tuple[CorpusBundle, RetrievalBackend]:
    env_corpus = os.environ.get("PAGEGROUND_CORPUS_DIR")
    resolved_corpus_dir = corpus_dir or (Path(env_corpus) if env_corpus and bundle is None else None)
    if resolved_corpus_dir is not None:
        built = load_parquet_corpus(resolved_corpus_dir)
        env_tasks = os.environ.get("PAGEGROUND_TASKS_PATH")
        resolved_tasks = tasks_path or (Path(env_tasks) if env_tasks else None)
        tasks = load_tasks_file(resolved_tasks) if resolved_tasks is not None else ()
        loaded = built.to_bundle(tasks=tasks)
        resolved_backend = backend or open_corpus_backend(resolved_corpus_dir)
        return loaded, resolved_backend
    loaded = bundle or load_sample_bundle(default_data_path())
    resolved_backend = backend or BM25MemoryBackend.from_bundle(loaded)
    return loaded, resolved_backend


def create_app(
    bundle: CorpusBundle | None = None,
    *,
    backend: RetrievalBackend | None = None,
    corpus_dir: Path | None = None,
    tasks_path: Path | None = None,
) -> FastAPI:
    loaded, active_backend = _resolve_bundle_and_backend(bundle, backend, corpus_dir, tasks_path)
    shared_t1: dict[str, WebTierDoc] = {}
    sessions: dict[str, PageGroundOpenEnv] = {}

    app = FastAPI(title="PageGround OpenEnv", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        payload: dict[str, object] = {
            "status": "ok",
            "backend": type(active_backend).__name__,
            "documents": len(loaded.documents),
            "pages": len(loaded.pages),
            "tasks": len(loaded.tasks),
            "active_sessions": len(sessions),
            "t1_write_through_docs": len(shared_t1),
        }
        if isinstance(active_backend, ParquetCorpusBackend):
            payload["chunks"] = active_backend.index.chunk_count
            payload["sections"] = len(active_backend.corpus.sections)
        return payload

    @app.post("/reset")
    def reset_env(req: ResetRequest) -> dict[str, object]:
        cache = shared_t1 if req.share_write_through else {}
        env = PageGroundOpenEnv(loaded, backend=active_backend, write_through_cache=cache)
        try:
            obs = env.reset(task_id=req.task_id, episode_id=req.episode_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown task_id {req.task_id!r}") from exc
        sessions[env.state.episode_id] = env
        return {
            "episode_id": env.state.episode_id,
            "content": obs.content,
            "reward": obs.reward,
            "done": obs.done,
            "state": env.state.to_dict(),
        }

    @app.post("/step")
    def step_env(req: StepRequest) -> dict[str, object]:
        env = sessions.get(req.episode_id)
        if env is None:
            raise HTTPException(status_code=404, detail=f"unknown episode_id {req.episode_id!r}")
        obs = env.step(EnvAction(tool_name=req.tool_name, arguments=dict(req.arguments)))
        return {
            "episode_id": req.episode_id,
            "content": obs.content,
            "reward": obs.reward,
            "done": obs.done,
            "channels": obs.channels.as_dict() if obs.channels is not None else None,
            "state": env.state.to_dict(),
        }

    @app.get("/state/{episode_id}")
    def get_state(episode_id: str) -> dict[str, object]:
        env = sessions.get(episode_id)
        if env is None:
            raise HTTPException(status_code=404, detail=f"unknown episode_id {episode_id!r}")
        return env.state.to_dict()

    return app


@cli.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (0.0.0.0 inside containers)."),
    port: int = typer.Option(7860, "--port", help="Bind port (7860 matches Hugging Face Docker Spaces)."),
    data_path: Path | None = typer.Option(None, "--data-path", help="Optional corpus bundle JSON override."),
    corpus_dir: Path | None = typer.Option(
        None, "--corpus-dir", help="Optional built Parquet corpus directory (e.g. `build/pageground-corpus`)."
    ),
    tasks_path: Path | None = typer.Option(
        None, "--tasks-path", help="Optional task manifest JSON/JSONL paired with `--corpus-dir`."
    ),
) -> None:
    """Start the PageGround OpenEnv FastAPI server."""
    bundle = load_sample_bundle(data_path) if data_path and corpus_dir is None else None
    uvicorn.run(create_app(bundle, corpus_dir=corpus_dir, tasks_path=tasks_path), host=host, port=port)


def main() -> None:
    cli()
