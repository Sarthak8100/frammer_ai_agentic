"""Graph behaviour tests with a scripted fake LLM (no API key or network needed).

Run from the repo root:  python -m pytest gc_agentic/tests -q
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest
from langgraph.checkpoint.memory import MemorySaver

from gc_agentic.config import Settings
from gc_agentic.context import AgentContext
from gc_agentic.llm import GeminiLLM
from gc_agentic.schemas import QueryPlan, RouteDecision, SQLDraft, Verification
from gc_agentic.service import AgenticPipeline, create_checkpointer, postgres_conninfo

GOOD_SQL = ("SELECT c.Channel_Name, COUNT(*) AS uploads FROM fact_input_video_operations f "
            "JOIN dim_channel_client c ON f.Channel_ID = c.Channel_ID "
            "GROUP BY c.Channel_Name ORDER BY uploads DESC LIMIT 5")
RAW_ID_SQL = ("SELECT Language_ID, COUNT(*) AS uploads FROM fact_input_video_operations "
              "WHERE Language_ID LIKE 'LANG_%' GROUP BY Language_ID ORDER BY uploads DESC LIMIT 5")
BROKEN_SQL = "SELECT no_such_column FROM fact_input_video_operations"

# Keys the frontend's NlpPipelineResult type reads (frontend/src/lib/api.ts).
FRONTEND_KEYS = {"question", "response_type", "route", "route_reason", "answer_nl", "sql", "columns",
                 "df_records", "kpi_matches", "plan", "plan_ms", "retrieved_examples", "attempts",
                 "filters", "verification", "sanity", "error"}


class FakeLLM:
    """Returns scripted outputs per schema. A list is consumed in order; a callable gets the prompt vars."""

    def __init__(self, structured: dict | None = None, text=None):
        self.structured = dict(structured or {})
        self.text = text if text is not None else (lambda v: "Channel A leads uploads.")
        self.calls: list[tuple[str, dict]] = []

    @staticmethod
    def _next(source, variables):
        if callable(source):
            return source(variables)
        return source.pop(0)

    def invoke_structured(self, prompt, schema, /, **variables):
        self.calls.append((schema.__name__, variables))
        value = self._next(self.structured[schema], variables)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, schema) else schema(**value)

    def invoke_text(self, prompt, /, **variables):
        self.calls.append(("text", variables))
        return self._next(self.text, variables)

    def count(self, name: str) -> int:
        return sum(1 for n, _ in self.calls if n == name)


def sql_route(_):
    return {"route": "SQL", "reason": "asks for numbers"}


def simple_plan(_):
    return {"complexity": "SIMPLE", "plan": [{"step": 1, "description": "count uploads",
                                              "tables": ["fact_input_video_operations"]}]}


def always_pass(_):
    return {"verdict": "PASS", "reason": "ok"}


def draft(sql):
    return {"sql": sql, "filters_applied": ["Top 5"], "reason": "count per channel"}


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    base = Settings.from_env()
    return replace(base, db_path=tmp_path_factory.mktemp("db") / "frammer.db", use_chroma=False, api_keys=())


def make_pipeline(settings: Settings, llm) -> AgenticPipeline:
    return AgenticPipeline(AgentContext.create(settings=settings, llm=llm), checkpointer=MemorySaver())


def test_kpi_question_takes_rag_branch(settings):
    llm = FakeLLM({RouteDecision: [{"route": "KPI", "reason": "definition"}]},
                  text=lambda v: "Clip Multiplication is clips per video.")
    payload = make_pipeline(settings, llm).run("What is Clip Multiplication?")

    assert payload["route"] == "KPI" and payload["response_type"] == "information"
    assert payload["answer_nl"] == "Clip Multiplication is clips per video."
    assert any(m["name"] == "Clip Multiplication" for m in payload["kpi_matches"])
    assert payload["sql"] is None and llm.count("SQLDraft") == 0
    assert payload["trace"] == ["contextualize:skipped", "router:KPI", "kpi_answer", "finalize"]


def test_sql_happy_path_runs_retrievers_in_parallel(settings):
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: [draft(GOOD_SQL)], Verification: always_pass})
    payload = make_pipeline(settings, llm).run("Which channel uploaded the most videos?")

    assert FRONTEND_KEYS <= payload.keys()
    assert payload["route"] == "SQL" and payload["error"] is None
    assert payload["columns"] == ["Channel_Name", "uploads"] and len(payload["df_records"]) == 5
    assert payload["sanity"]["passed"] is True
    assert payload["answer_nl"] == "Channel A leads uploads."
    assert len(payload["attempts"]) == 1 and payload["attempts"][0]["verdict"] == "PASS"
    assert payload["retrieved_examples"], "BM25 few-shot examples should be retrieved"
    assert "fact_input_video_operations" in payload["schema_tables"]
    # Both retrievers ran in the same superstep, before the planner.
    trace = payload["trace"]
    assert {"schema_retriever", "example_retriever"} <= set(trace[2:4])
    assert trace.index("planner") == 4


def test_verifier_failure_feeds_fix_hint_back(settings):
    verdicts = [{"verdict": "FAIL", "reason": "missing join", "fix_hint": "JOIN dim_channel_client"},
                {"verdict": "PASS", "reason": "ok"}]
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: [draft(RAW_ID_SQL), draft(GOOD_SQL)], Verification: verdicts})
    payload = make_pipeline(settings, llm).run("Which channel uploaded the most videos?")

    assert [a["verdict"] for a in payload["attempts"]] == ["FAIL", "PASS"]
    second_generation = [v for n, v in llm.calls if n == "SQLDraft"][1]
    assert "JOIN dim_channel_client" in second_generation["feedback_block"]
    assert payload["sql"] == GOOD_SQL and payload["sanity"]["passed"]


def test_database_error_triggers_self_correction(settings):
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: [draft(BROKEN_SQL), draft(GOOD_SQL)], Verification: always_pass})
    payload = make_pipeline(settings, llm).run("Which channel uploaded the most videos?")

    assert "no such column" in payload["attempts"][0]["execution_error"]
    second_generation = [v for n, v in llm.calls if n == "SQLDraft"][1]
    assert "no such column" in second_generation["feedback_block"]
    assert payload["error"] is None and len(payload["df_records"]) == 5


def test_raw_id_result_triggers_retry(settings):
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: [draft(RAW_ID_SQL), draft(GOOD_SQL)], Verification: always_pass})
    payload = make_pipeline(settings, llm).run("Uploads per channel")

    assert len(payload["attempts"]) == 2
    assert "sanity_checker:warn" in payload["trace"]
    assert payload["columns"][0] == "Channel_Name" and payload["sanity"]["passed"]


def test_out_of_retries_still_returns_best_effort_result(settings):
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan, SQLDraft: lambda v: draft(GOOD_SQL),
                   Verification: lambda v: {"verdict": "FAIL", "reason": "unsure", "fix_hint": "try again"}})
    payload = make_pipeline(settings, llm).run("Which channel uploaded the most videos?")

    assert len(payload["attempts"]) == settings.max_attempts
    assert payload["df_records"] and payload["sanity"]["warning"] == "Max retries reached."


def test_write_statements_are_blocked(settings):
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: lambda v: draft("DELETE FROM dim_platform"), Verification: always_pass})
    payload = make_pipeline(settings, llm).run("Remove all platforms")

    assert llm.count("Verification") == 0, "guardrail rejects writes without asking the LLM"
    assert "read-only" in payload["error"]
    with closing(sqlite3.connect(settings.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM dim_platform").fetchone()[0] > 0


def test_follow_up_question_uses_thread_memory(settings):
    def rewrite(variables):
        if "history" in variables:
            assert "Which channel uploaded the most videos?" in variables["history"]
            return "Which channel uploaded the most videos, broken down by platform?"
        return "Channel A leads uploads."

    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: lambda v: draft(GOOD_SQL), Verification: always_pass}, text=rewrite)
    pipeline = make_pipeline(settings, llm)
    pipeline.run("Which channel uploaded the most videos?", thread_id="t1")
    second = pipeline.run("now by platform", thread_id="t1")

    assert second["standalone_question"] == "Which channel uploaded the most videos, broken down by platform?"
    assert len(second["attempts"]) == 1, "per-turn state must reset between turns"
    history = pipeline.stateful.get_state({"configurable": {"thread_id": "t1"}}).values["history"]
    assert [h["question"] for h in history] == ["Which channel uploaded the most videos?", "now by platform"]


def test_missing_api_key_degrades_gracefully(settings):
    payload = make_pipeline(settings, GeminiLLM(api_keys=(), model="gemini-2.5-flash")).run("How many uploads?")

    assert payload["route"] == "SQL" and payload["route_reason"] == "Fallback to SQL on error"
    assert "API keys are not configured" in payload["error"]
    assert payload["attempts"][0]["verdict"] == "GENERATION_FAILED"


def test_stream_emits_one_event_per_node(settings):
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: [draft(GOOD_SQL)], Verification: always_pass})
    events = list(make_pipeline(settings, llm).stream("Which channel uploaded the most videos?"))

    nodes = [e["node"] for e in events if e["event"] == "node"]
    assert nodes[0] == "contextualize" and nodes[-1] == "finalize" and "executor" in nodes
    assert events[-1]["event"] == "result" and len(events[-1]["payload"]["df_records"]) == 5


def test_new_chat_deletes_thread_memory(settings):
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: lambda v: draft(GOOD_SQL), Verification: always_pass})
    pipeline = make_pipeline(settings, llm)
    pipeline.run("Which channel uploaded the most videos?", thread_id="t-del")
    pipeline.delete_thread("t-del")

    assert pipeline.stateful.get_state({"configurable": {"thread_id": "t-del"}}).values == {}
    pipeline.run("now by platform", thread_id="t-del")
    rewrites = [v for n, v in llm.calls if n == "text" and "history" in v]
    assert rewrites == [], "no history after deletion, so contextualize must not call the LLM"


def test_memory_survives_restart_with_shared_store(settings):
    """A persistent checkpointer (Postgres in production) keeps memory across server restarts."""
    store = MemorySaver()  # stands in for Postgres: outlives the pipeline objects
    llm = FakeLLM({RouteDecision: sql_route, QueryPlan: simple_plan,
                   SQLDraft: lambda v: draft(GOOD_SQL), Verification: always_pass},
                  text=lambda v: "rewritten follow-up" if "history" in v else "summary")
    ctx = AgentContext.create(settings=settings, llm=llm)
    AgenticPipeline(ctx, checkpointer=store).run("Which channel uploaded the most videos?", thread_id="t-r")
    after_restart = AgenticPipeline(ctx, checkpointer=store).run("now by platform", thread_id="t-r")

    assert after_restart["standalone_question"] == "rewritten follow-up"


@pytest.mark.parametrize("url, expected", [
    ("postgresql+asyncpg://u:p@db:5432/app", "postgresql://u:p@db:5432/app"),
    ("postgres://u:p@db/app?ssl=require", "postgresql://u:p@db/app?sslmode=require"),
    ("postgresql+asyncpg://u:p@db/app?ssl=true", "postgresql://u:p@db/app?sslmode=require"),
    ("sqlite+aiosqlite:///./local.db", None),
    ("", None),
    (None, None),
])
def test_postgres_conninfo(url, expected):
    assert postgres_conninfo(url) == expected


def test_checkpointer_falls_back_to_memory(monkeypatch):
    for name in ("GC_AGENTIC_MEMORY", "GC_AGENTIC_CHECKPOINT_URL", "SYNC_DATABASE_URL", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert isinstance(create_checkpointer(), MemorySaver)

    # Unreachable server: must not crash the app, just fall back.
    monkeypatch.setenv("GC_AGENTIC_CHECKPOINT_URL", "postgresql://u:p@127.0.0.1:1/none?connect_timeout=1")
    assert isinstance(create_checkpointer(), MemorySaver)