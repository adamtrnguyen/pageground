"""FastAPI HTTP server and CLI for PageGround OpenEnv (Docker, Apptainer, and HF Spaces :7860)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import typer
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pageground_core.schema import CorpusBundle, WebTierDoc, load_sample_bundle
from pageground_env.env import EnvAction, PageGroundOpenEnv
from pageground_env.retrieval import BM25MemoryBackend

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


def create_app(bundle: CorpusBundle | None = None) -> FastAPI:
    loaded = bundle or load_sample_bundle(default_data_path())
    backend = BM25MemoryBackend.from_bundle(loaded)
    shared_t1: dict[str, WebTierDoc] = {}
    sessions: dict[str, PageGroundOpenEnv] = {}

    app = FastAPI(title="PageGround OpenEnv", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {
            "status": "ok",
            "documents": len(loaded.documents),
            "pages": len(loaded.pages),
            "tasks": len(loaded.tasks),
            "active_sessions": len(sessions),
            "t1_write_through_docs": len(shared_t1),
        }

    @app.post("/reset")
    def reset_env(req: ResetRequest) -> dict[str, object]:
        cache = shared_t1 if req.share_write_through else {}
        env = PageGroundOpenEnv(loaded, backend=backend, write_through_cache=cache)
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
) -> None:
    """Start the PageGround OpenEnv FastAPI server."""
    bundle = load_sample_bundle(data_path) if data_path else None
    uvicorn.run(create_app(bundle), host=host, port=port)


def main() -> None:
    cli()
