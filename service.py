"""Public entry points: run or stream the agent and shape the API response."""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from langgraph.checkpoint.memory import MemorySaver

from .context import AgentContext
from .graph import build_graph
from .state import new_turn

logger = logging.getLogger(__name__)
RECURSION_LIMIT = 50


# --------------------------------------------------------------------------- #
# Chat memory storage
# --------------------------------------------------------------------------- #

def postgres_conninfo(url: str | None) -> str | None:
    """Turn an app database URL into a psycopg connection string, or None if it is not Postgres.

    The main app uses SQLAlchemy URLs such as ``postgresql+asyncpg://...?ssl=require``;
    psycopg wants ``postgresql://...?sslmode=require``.
    """
    if not url or "://" not in url:
        return None
    scheme, rest = url.strip().split("://", 1)
    if scheme.split("+", 1)[0] not in {"postgresql", "postgres"}:
        return None
    parts = urlsplit(f"postgresql://{rest}")
    query = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key == "ssl":  # asyncpg spelling
            key, value = "sslmode", ("require" if value.lower() in {"true", "1"} else value)
        query.append((key, value))
    return urlunsplit(parts._replace(query=urlencode(query)))


def create_checkpointer():
    """Where conversation memory lives.

    Postgres (shared by all workers, survives restarts) when a Postgres URL is configured,
    otherwise in-process memory. Set ``GC_AGENTIC_MEMORY=memory`` to force in-process memory.
    """
    if os.getenv("GC_AGENTIC_MEMORY", "").lower() == "memory":
        return MemorySaver()
    conninfo = postgres_conninfo(
        os.getenv("GC_AGENTIC_CHECKPOINT_URL") or os.getenv("SYNC_DATABASE_URL") or os.getenv("DATABASE_URL")
    )
    if not conninfo:
        logger.info("No Postgres URL configured; chat memory is in-process and is lost on restart")
        return MemorySaver()
    pool = None
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=conninfo,
            min_size=1,
            max_size=int(os.getenv("GC_AGENTIC_MEMORY_POOL_SIZE", "5")),
            timeout=15,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
        )
        saver = PostgresSaver(pool)
        saver.setup()  # creates the checkpoint tables on first run; safe to repeat
        logger.info("Chat memory stored in Postgres")
        return saver
    except Exception as exc:
        if pool is not None:
            pool.close()
        logger.warning("Postgres chat memory unavailable (%s); falling back to in-process memory",
                       type(exc).__name__)
        return MemorySaver()


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #

class AgenticPipeline:
    """Holds two compiled graphs over the same nodes.

    * ``stateless`` - no checkpointer; used when the caller sends no ``thread_id``.
    * ``stateful``  - checkpointer keyed by ``thread_id`` so follow-up questions see
      earlier turns. Postgres when configured (see ``create_checkpointer``).
    """

    def __init__(self, ctx: AgentContext | None = None, checkpointer=None):
        self.ctx = ctx or AgentContext.create()
        self.checkpointer = checkpointer if checkpointer is not None else create_checkpointer()
        self.stateless = build_graph(self.ctx)
        self.stateful = build_graph(self.ctx, checkpointer=self.checkpointer)

    def _prepare(self, question: str, saved_kpis, thread_id: str | None):
        self.ctx.kpi_retriever.sync(saved_kpis)
        graph = self.stateful if thread_id else self.stateless
        config: dict[str, Any] = {"recursion_limit": RECURSION_LIMIT, "run_name": "gc_agentic",
                                  "tags": ["gc_agentic"]}
        if thread_id:
            config["configurable"] = {"thread_id": thread_id}
        return graph, new_turn(question.strip()), config

    def run(self, question: str, saved_kpis: list[tuple[str, str]] | None = None,
            thread_id: str | None = None) -> dict[str, Any]:
        graph, inputs, config = self._prepare(question, saved_kpis, thread_id)
        # durability="exit": save one checkpoint per question instead of one per node.
        final_state = graph.invoke(inputs, config=config, durability="exit")
        return to_payload(final_state, thread_id)

    def delete_thread(self, thread_id: str) -> None:
        """Forget a conversation (used by the frontend's "New chat" button)."""
        self.checkpointer.delete_thread(thread_id)

    def stream(self, question: str, saved_kpis: list[tuple[str, str]] | None = None,
               thread_id: str | None = None) -> Iterator[dict[str, Any]]:
        """Yield ``{"event": "node", ...}`` as each node finishes, then ``{"event": "result", ...}``."""
        graph, inputs, config = self._prepare(question, saved_kpis, thread_id)
        state: dict[str, Any] = {}
        for chunk in graph.stream(inputs, config=config, stream_mode=["updates", "values"], durability="exit"):
            mode, data = chunk
            if mode == "values":
                state = data
            else:
                for node, update in data.items():
                    yield {"event": "node", "node": node, "trace": (update or {}).get("trace", [])}
        yield {"event": "result", "payload": to_payload(state, thread_id)}


def to_payload(state: dict[str, Any], thread_id: str | None = None) -> dict[str, Any]:
    """Same shape as ``app.nlp.pipeline.execute_pipeline`` so the frontend works unchanged."""
    is_kpi = state.get("route") == "KPI"
    payload: dict[str, Any] = {
        "question": state.get("question"),
        "response_type": "information" if is_kpi else "query",
        "route": "KPI" if is_kpi else "SQL",
        "route_reason": state.get("route_reason"),
        "answer_nl": state.get("answer_nl"),
        "kpi_matches": state.get("kpi_matches") or [],
        "plan": None if is_kpi else state.get("plan"),
        "plan_ms": 0 if is_kpi else state.get("plan_ms"),
        "retrieved_examples": [] if is_kpi else state.get("examples") or [],
        "attempts": state.get("attempts") or [],
        "sql": state.get("sql"),
        "filters": state.get("filters") or [],
        "df_records": state.get("df_records") or [],
        "columns": state.get("columns") or [],
        "error": state.get("error"),
        "verification": state.get("verification"),
        "sanity": state.get("sanity"),
        # Additions from the agentic version (ignored by the current frontend).
        "engine": "langgraph",
        "standalone_question": state.get("standalone_question"),
        "trace": state.get("trace") or [],
        "thread_id": thread_id,
    }
    if not is_kpi:
        payload["schema_tables"] = state.get("schema_tables") or []
    return payload


_DEFAULT: AgenticPipeline | None = None
_DEFAULT_LOCK = threading.Lock()


def get_pipeline() -> AgenticPipeline:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = AgenticPipeline()
        return _DEFAULT


def execute_pipeline(question: str, saved_kpis: list[tuple[str, str]] | None = None,
                     thread_id: str | None = None) -> dict[str, Any]:
    """Drop-in replacement for ``app.nlp.pipeline.execute_pipeline``."""
    return get_pipeline().run(question, saved_kpis=saved_kpis, thread_id=thread_id)
