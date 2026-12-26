"""FastAPI HTTP server and CLI for PageGround OpenEnv (Docker, Apptainer, and HF Spaces :7860)."""

from __future__ import annotations

import functools
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

if TYPE_CHECKING:
    from fastapi import FastAPI

    from pageground_core.schema import CorpusBundle, WebTierDoc
    from pageground_env.env import EnvState, PageGroundOpenEnv
    from pageground_env.retrieval import RetrievalBackend

cli = typer.Typer(help="Serve the PageGround OpenEnv FastAPI server.")


@functools.cache
def _request_models() -> tuple[type[Any], type[Any]]:
    from pydantic import BaseModel, Field

    class ResetRequest(BaseModel):
        task_id: str | None = None
        episode_id: str | None = None
        share_write_through: bool = True

    class StepRequest(BaseModel):
        episode_id: str
        tool_name: str
        arguments: dict[str, Any] = Field(default_factory=dict)

    return ResetRequest, StepRequest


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
    from pageground_core.corpus import load_parquet_corpus
    from pageground_core.schema import load_sample_bundle, load_tasks_file
    from pageground_env.retrieval import BM25MemoryBackend, open_corpus_backend

    env_corpus = os.environ.get("PAGEGROUND_CORPUS_DIR")
    resolved_corpus_dir = corpus_dir or (Path(env_corpus) if env_corpus and bundle is None else None)
    if resolved_corpus_dir is not None:
        built = load_parquet_corpus(resolved_corpus_dir)
        env_tasks = os.environ.get("PAGEGROUND_TASKS_PATH")
        resolved_tasks = tasks_path or (Path(env_tasks) if env_tasks else None)
        tasks = load_tasks_file(resolved_tasks) if resolved_tasks is not None else ()
        loaded = built.to_bundle(tasks=tasks)
        resolved_backend = backend or open_corpus_backend(resolved_corpus_dir, built=built)
        return loaded, resolved_backend
    loaded = bundle or load_sample_bundle(default_data_path())
    resolved_backend = backend or BM25MemoryBackend.from_bundle(loaded)
    return loaded, resolved_backend


class _SessionStore:
    """Thread-safe bounded registry of active OpenEnv sessions and completed `EnvState` snapshots."""

    def __init__(self, *, max_sessions: int = 1024, max_completed_states: int = 256) -> None:
        self._lock = threading.Lock()
        self._active: OrderedDict[str, PageGroundOpenEnv] = OrderedDict()
        self._completed: OrderedDict[str, EnvState] = OrderedDict()
        self._max_sessions = max(1, max_sessions)
        self._max_completed = max(1, max_completed_states)

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def register(self, episode_id: str, env: PageGroundOpenEnv) -> None:
        with self._lock:
            self._completed.pop(episode_id, None)
            self._active[episode_id] = env
            self._active.move_to_end(episode_id)
            while len(self._active) > self._max_sessions:
                self._active.popitem(last=False)

    def get_active_or_done(self, episode_id: str) -> tuple[PageGroundOpenEnv | None, EnvState | None]:
        with self._lock:
            env = self._active.get(episode_id)
            if env is not None:
                return env, None
            return None, self._completed.get(episode_id)

    def mark_done(self, episode_id: str, final_state: EnvState) -> None:
        with self._lock:
            self._active.pop(episode_id, None)
            self._completed[episode_id] = final_state
            self._completed.move_to_end(episode_id)
            while len(self._completed) > self._max_completed:
                self._completed.popitem(last=False)


def _build_healthz_payload(
    loaded: CorpusBundle,
    active_backend: RetrievalBackend,
    store: _SessionStore,
    shared_t1: dict[str, WebTierDoc],
    shared_t1_lock: threading.RLock,
) -> dict[str, object]:
    from pageground_env.retrieval import ParquetCorpusBackend

    with shared_t1_lock:
        t1_docs = len(shared_t1)
    payload: dict[str, object] = {
        "status": "ok",
        "backend": type(active_backend).__name__,
        "documents": len(loaded.documents),
        "pages": len(loaded.pages),
        "tasks": len(loaded.tasks),
        "active_sessions": store.active_count(),
        "t1_write_through_docs": t1_docs,
    }
    if isinstance(active_backend, ParquetCorpusBackend):
        payload["chunks"] = active_backend.index.chunk_count
        payload["sections"] = len(active_backend.corpus.sections)
    return payload


def _execute_step(store: _SessionStore, req: Any) -> dict[str, object]:
    from fastapi import HTTPException

    from pageground_env.env import EnvAction

    env, done_state = store.get_active_or_done(req.episode_id)
    if env is None:
        if done_state is not None:
            return {
                "episode_id": req.episode_id,
                "content": '{"error": "episode already finished"}',
                "reward": 0.0,
                "done": True,
                "channels": None,
                "state": done_state.to_dict(),
            }
        raise HTTPException(status_code=404, detail=f"unknown episode_id {req.episode_id!r}")
    obs = env.step(EnvAction(tool_name=req.tool_name, arguments=dict(req.arguments)))
    final_state = env.state
    if obs.done:
        store.mark_done(req.episode_id, final_state)
    return {
        "episode_id": req.episode_id,
        "content": obs.content,
        "reward": obs.reward,
        "done": obs.done,
        "channels": obs.channels.as_dict() if obs.channels is not None else None,
        "state": final_state.to_dict(),
    }


def create_app(
    bundle: CorpusBundle | None = None,
    *,
    backend: RetrievalBackend | None = None,
    corpus_dir: Path | None = None,
    tasks_path: Path | None = None,
    max_sessions: int = 1024,
    max_completed_states: int = 256,
) -> FastAPI:
    from fastapi import FastAPI, HTTPException

    from pageground_env.env import PageGroundOpenEnv

    loaded, active_backend = _resolve_bundle_and_backend(bundle, backend, corpus_dir, tasks_path)
    tasks_by_id = {t.task_id: t for t in loaded.tasks}
    shared_t1: dict[str, WebTierDoc] = {}
    shared_t1_lock = threading.RLock()
    store = _SessionStore(max_sessions=max_sessions, max_completed_states=max_completed_states)
    reset_model, step_model = _request_models()

    app = FastAPI(title="PageGround OpenEnv", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return _build_healthz_payload(loaded, active_backend, store, shared_t1, shared_t1_lock)

    def reset_env(req: Any) -> dict[str, object]:
        cache = shared_t1 if req.share_write_through else {}
        lock = shared_t1_lock if req.share_write_through else None
        env = PageGroundOpenEnv(
            loaded,
            backend=active_backend,
            write_through_cache=cache,
            write_through_lock=lock,
            tasks_by_id=tasks_by_id,
        )
        try:
            obs = env.reset(task_id=req.task_id, episode_id=req.episode_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown task_id {req.task_id!r}") from exc
        store.register(env.state.episode_id, env)
        return {
            "episode_id": env.state.episode_id,
            "content": obs.content,
            "reward": obs.reward,
            "done": obs.done,
            "state": env.state.to_dict(),
        }

    def step_env(req: Any) -> dict[str, object]:
        return _execute_step(store, req)

    reset_env.__annotations__["req"] = reset_model
    step_env.__annotations__["req"] = step_model
    app.post("/reset")(reset_env)
    app.post("/step")(step_env)

    @app.get("/state/{episode_id}")
    def get_state(episode_id: str) -> dict[str, object]:
        env, done_state = store.get_active_or_done(episode_id)
        if env is not None:
            return env.state.to_dict()
        if done_state is not None:
            return done_state.to_dict()
        raise HTTPException(status_code=404, detail=f"unknown episode_id {episode_id!r}")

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
    import uvicorn

    from pageground_core.schema import load_sample_bundle

    bundle = load_sample_bundle(data_path) if data_path and corpus_dir is None else None
    uvicorn.run(create_app(bundle, corpus_dir=corpus_dir, tasks_path=tasks_path), host=host, port=port)


def main() -> None:
    cli()
