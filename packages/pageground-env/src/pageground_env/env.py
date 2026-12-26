"""OpenEnv-compliant tiered write-through provenance RAG environment (`PageGroundOpenEnv`)."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

from pageground_core.provenance import score_task, tokenize_words
from pageground_core.schema import (
    BenchTask,
    CorpusBundle,
    RewardChannels,
    TieredCostConfig,
    WebTierDoc,
    coerce_int,
)
from pageground_env.retrieval import BM25MemoryBackend, RetrievalBackend


@dataclass(frozen=True)
class EnvAction:
    tool_name: str
    arguments: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvState:
    episode_id: str
    task_id: str
    turns: int = 0
    t0_calls: int = 0
    t1_hits: int = 0
    t2_calls: int = 0
    t3_calls: int = 0
    total_spend_usd: float = 0.0
    done: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class EnvObservation:
    content: str
    reward: float
    done: bool
    channels: RewardChannels | None = None
    info: dict[str, object] = field(default_factory=dict)


def _rank_web_docs(query: str, docs: list[WebTierDoc], k: int) -> list[tuple[float, WebTierDoc]]:
    q_toks = set(tokenize_words(query))
    if not q_toks:
        return []
    scored: list[tuple[float, WebTierDoc]] = []
    for doc in docs:
        d_toks = set(tokenize_words(f"{doc.title} {doc.text}"))
        overlap = len(q_toks & d_toks) / len(q_toks)
        if overlap > 0.0:
            scored.append((overlap, doc))
    scored.sort(key=lambda pair: (-pair[0], pair[1].document_id))
    return scored[: max(1, k)]


class PageGroundOpenEnv:
    """Two-phase Search -> Deep-Read OpenEnv with T0 -> T1 write-through -> T2 -> T3 tiers.

    Declares `SUPPORTS_CONCURRENT_SESSIONS = True` for OpenEnv / FastAPI session mounting.
    Pass a shared `write_through_cache` dict across episodes to measure 1,000-query amortization.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(
        self,
        bundle: CorpusBundle,
        *,
        backend: RetrievalBackend | None = None,
        write_through_cache: dict[str, WebTierDoc] | None = None,
        write_through_lock: threading.RLock | None = None,
        tasks_by_id: Mapping[str, BenchTask] | None = None,
        cost_cfg: TieredCostConfig | None = None,
        max_turns: int = 12,
    ) -> None:
        self._bundle = bundle
        self._backend = backend or BM25MemoryBackend.from_bundle(bundle)
        self._tasks_by_id: Mapping[str, BenchTask] = (
            tasks_by_id if tasks_by_id is not None else {t.task_id: t for t in bundle.tasks}
        )
        self._t1_cache: dict[str, WebTierDoc] = write_through_cache if write_through_cache is not None else {}
        self._t1_lock = write_through_lock
        self._cost_cfg = cost_cfg or TieredCostConfig()
        self._max_turns = max_turns
        self._active_task: BenchTask | None = None
        self._state = EnvState(episode_id="", task_id="")

    @property
    def state(self) -> EnvState:
        return self._state

    @property
    def write_through_size(self) -> int:
        if self._t1_lock is not None:
            with self._t1_lock:
                return len(self._t1_cache)
        return len(self._t1_cache)

    def _t1_get(self, document_id: str) -> WebTierDoc | None:
        if self._t1_lock is not None:
            with self._t1_lock:
                return self._t1_cache.get(document_id)
        return self._t1_cache.get(document_id)

    def _t1_snapshot(self) -> list[WebTierDoc]:
        if self._t1_lock is not None:
            with self._t1_lock:
                return list(self._t1_cache.values())
        return list(self._t1_cache.values())

    def _t1_put(self, doc: WebTierDoc) -> None:
        if self._t1_lock is not None:
            with self._t1_lock:
                self._t1_cache[doc.document_id] = doc
            return
        self._t1_cache[doc.document_id] = doc

    def _lookup_page(self, document_id: str, pdf_page: int) -> str:
        local = self._backend.read_page(document_id, pdf_page)
        if local is not None:
            return local
        cached = self._t1_get(document_id)
        if cached is not None and pdf_page == 1:
            return cached.text
        return ""

    def reset(self, *, task_id: str | None = None, episode_id: str | None = None) -> EnvObservation:
        if not self._bundle.tasks:
            raise ValueError("CorpusBundle contains no tasks")
        task = self._tasks_by_id[task_id] if task_id else self._bundle.tasks[0]
        self._active_task = task
        self._state = EnvState(
            episode_id=episode_id or str(uuid.uuid4()),
            task_id=task.task_id,
        )
        payload = {
            "episode_id": self._state.episode_id,
            "task_id": task.task_id,
            "suite": task.suite,
            "prompt": task.prompt,
            "tools": [
                "search_local",
                "read_page",
                "read_toc",
                "search_web_t2",
                "search_web_t3",
                "submit_answer",
            ],
        }
        return EnvObservation(content=json.dumps(payload, ensure_ascii=False), reward=0.0, done=False)

    def step(self, action: EnvAction) -> EnvObservation:
        if self._active_task is None:
            raise RuntimeError("Environment must be reset() before step()")
        if self._state.done:
            return EnvObservation(content='{"error": "episode already finished"}', reward=0.0, done=True)

        self._state = EnvState(
            episode_id=self._state.episode_id,
            task_id=self._state.task_id,
            turns=self._state.turns + 1,
            t0_calls=self._state.t0_calls,
            t1_hits=self._state.t1_hits,
            t2_calls=self._state.t2_calls,
            t3_calls=self._state.t3_calls,
            total_spend_usd=self._state.total_spend_usd,
            done=False,
        )

        handlers = {
            "search_local": self._step_search_local,
            "read_page": self._step_read_page,
            "read_toc": self._step_read_toc,
            "search_web_t2": self._step_web_t2,
            "search_web_t3": self._step_web_t3,
            "submit_answer": self._step_submit,
        }
        handler = handlers.get(action.tool_name)
        if handler is None:
            return self._finish_or_continue({"error": f"unknown tool {action.tool_name!r}"})
        return handler(action.arguments)

    def _bump(
        self,
        *,
        t0: int = 0,
        t1: int = 0,
        t2: int = 0,
        t3: int = 0,
        spend: float = 0.0,
        done: bool = False,
    ) -> None:
        s = self._state
        self._state = EnvState(
            episode_id=s.episode_id,
            task_id=s.task_id,
            turns=s.turns,
            t0_calls=s.t0_calls + t0,
            t1_hits=s.t1_hits + t1,
            t2_calls=s.t2_calls + t2,
            t3_calls=s.t3_calls + t3,
            total_spend_usd=round(s.total_spend_usd + spend, 6),
            done=done,
        )

    def _step_search_local(self, args: dict[str, object]) -> EnvObservation:
        question = str(args.get("question") or args.get("query") or "")
        terms = str(args.get("terms") or "")
        corpus = str(args.get("corpus") or "")
        doc_id = str(args.get("document_id") or "")
        k = coerce_int(args.get("k"), default=5)
        self._bump(t0=1, spend=self._cost_cfg.t0_local_usd)

        hits = [asdict(h) for h in self._backend.search(question, terms=terms, corpus=corpus, document_id=doc_id, k=k)]
        # Also consult T1 shared write-through web memory at $0 when corpus is unset or "web".
        t1_hits: list[dict[str, object]] = []
        if not corpus or corpus == "web":
            for score, wdoc in _rank_web_docs(f"{question} {terms}", self._t1_snapshot(), k):
                t1_hits.append(
                    {
                        "document_id": wdoc.document_id,
                        "corpus": "web",
                        "title": wdoc.title,
                        "pdf_page": 1,
                        "score": round(score, 4),
                        "snippet": wdoc.text[:260],
                        "tier": "T1_write_through",
                    }
                )
            if t1_hits:
                self._bump(t1=1, spend=self._cost_cfg.t1_write_through_usd)

        return self._finish_or_continue(
            {"tool": "search_local", "tier": "T0+T1", "cost_usd": 0.0, "hits": hits, "t1_cache_hits": t1_hits}
        )

    def _step_read_page(self, args: dict[str, object]) -> EnvObservation:
        doc_id = str(args.get("document_id") or "")
        pdf_page = coerce_int(args.get("pdf_page"), default=1)
        text = self._lookup_page(doc_id, pdf_page)
        if not text:
            return self._finish_or_continue({"tool": "read_page", "error": f"page not found: ({doc_id!r}, {pdf_page})"})
        return self._finish_or_continue(
            {"tool": "read_page", "document_id": doc_id, "pdf_page": pdf_page, "text": text}
        )

    def _step_read_toc(self, args: dict[str, object]) -> EnvObservation:
        doc_id = str(args.get("document_id") or "")
        entries = self._backend.read_toc(doc_id)
        return self._finish_or_continue({"tool": "read_toc", "document_id": doc_id, "entries": entries})

    def _step_web_t2(self, args: dict[str, object]) -> EnvObservation:
        query = str(args.get("query") or "")
        k = coerce_int(args.get("k"), default=3)
        self._bump(t2=1, spend=self._cost_cfg.t2_free_noisy_usd)
        hits = [
            {"document_id": d.document_id, "title": d.title, "score": round(s, 4), "snippet": d.text[:140]}
            for s, d in _rank_web_docs(query, list(self._bundle.web_t2), k)
        ]
        return self._finish_or_continue(
            {"tool": "search_web_t2", "tier": "T2_free_noisy", "cost_usd": 0.0, "hits": hits}
        )

    def _step_web_t3(self, args: dict[str, object]) -> EnvObservation:
        query = str(args.get("query") or "")
        k = coerce_int(args.get("k"), default=3)
        # Check T1 write-through cache first so repeat queries pay $0 automatically.
        cached = _rank_web_docs(query, self._t1_snapshot(), k)
        if cached and cached[0][0] >= 0.30:
            self._bump(t1=1, spend=self._cost_cfg.t1_write_through_usd)
            hits = [
                {"document_id": d.document_id, "title": d.title, "pdf_page": 1, "score": round(s, 4), "text": d.text}
                for s, d in cached
            ]
            return self._finish_or_continue(
                {
                    "tool": "search_web_t3",
                    "tier": "T1_write_through",
                    "cache_hit": True,
                    "cost_usd": 0.0,
                    "hits": hits,
                }
            )

        self._bump(t3=1, spend=self._cost_cfg.t3_paid_clean_usd)
        hits = []
        for s, d in _rank_web_docs(query, list(self._bundle.web_t3), k):
            self._t1_put(d)
            hits.append(
                {"document_id": d.document_id, "title": d.title, "pdf_page": 1, "score": round(s, 4), "text": d.text}
            )
        return self._finish_or_continue(
            {
                "tool": "search_web_t3",
                "tier": "T3_paid_clean",
                "cache_hit": False,
                "cost_usd": self._cost_cfg.t3_paid_clean_usd,
                "hits": hits,
            }
        )

    def _step_submit(self, args: dict[str, object]) -> EnvObservation:
        assert self._active_task is not None
        self._bump(done=True)
        raw_reply = args.get("raw")
        reply = str(raw_reply) if raw_reply is not None else json.dumps(args, ensure_ascii=False)
        graded = score_task(
            self._active_task,
            reply,
            self._lookup_page,
            t3_calls=self._state.t3_calls,
            turns=self._state.turns,
            cost_cfg=self._cost_cfg,
        )
        scalar = graded.channels.weighted_scalar()
        return EnvObservation(
            content=json.dumps(
                {
                    "tool": "submit_answer",
                    "passed": graded.passed,
                    "score": graded.score,
                    "reward": scalar,
                    "channels": graded.channels.as_dict(),
                    "explanation": graded.explanation,
                },
                ensure_ascii=False,
            ),
            reward=scalar,
            done=True,
            channels=graded.channels,
            info={"state": self._state.to_dict(), "details": dict(graded.details)},
        )

    def _finish_or_continue(self, payload: dict[str, object]) -> EnvObservation:
        if self._state.turns >= self._max_turns:
            self._bump(done=True)
            payload["timeout"] = True
            return EnvObservation(
                content=json.dumps(payload, ensure_ascii=False),
                reward=-0.25,
                done=True,
                channels=RewardChannels(0.0, 0.0, 0.0, 0.0),
                info={"state": self._state.to_dict(), "timeout": True},
            )
        return EnvObservation(
            content=json.dumps(payload, ensure_ascii=False),
            reward=0.0,
            done=False,
            info={"state": self._state.to_dict()},
        )
