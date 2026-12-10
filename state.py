"""Shared state that flows through the LangGraph agent."""
from __future__ import annotations

from typing import Annotated, Any, Optional, TypedDict

HISTORY_LIMIT = 10


def merge_trace(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Append node trace entries; passing ``None`` resets the trace for a new turn.

    A reducer is required because the two retrievers run in parallel and both write here.
    """
    if right is None:
        return []
    return (left or []) + right


def append_history(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Conversation memory persisted per thread by the checkpointer (bounded)."""
    return ((left or []) + (right or []))[-HISTORY_LIMIT:]


class AgentState(TypedDict, total=False):
    # ---- input -------------------------------------------------------------
    question: str

    # ---- conversation memory (survives across turns of one thread) ----------
    history: Annotated[list[dict[str, Any]], append_history]
    standalone_question: str

    # ---- routing -----------------------------------------------------------
    route: str                         # "SQL" | "KPI"
    route_reason: str

    # ---- KPI branch --------------------------------------------------------
    kpi_matches: list[dict[str, str]]

    # ---- SQL branch: retrieved context -------------------------------------
    schema_tables: list[str]
    schema: str
    examples: list[dict[str, Any]]
    plan: Optional[dict[str, Any]]
    plan_ms: float

    # ---- SQL branch: generate / verify / execute loop ----------------------
    attempt: int
    attempts: list[dict[str, Any]]     # one record per generation attempt
    sql: Optional[str]
    filters: list[str]
    feedback: str                      # why the previous attempt was rejected
    verification: Optional[dict[str, Any]]
    execution_error: Optional[str]
    df_records: list[dict[str, Any]]
    columns: list[str]
    sanity: Optional[dict[str, Any]]

    # ---- output ------------------------------------------------------------
    answer_nl: Optional[str]
    error: Optional[str]
    trace: Annotated[list[str], merge_trace]


def new_turn(question: str) -> dict[str, Any]:
    """Input for one invocation: the question plus a reset of every per-turn field.

    With a checkpointer the previous turn's values would otherwise leak into this one;
    ``history`` is deliberately absent so it carries over.
    """
    return {
        "question": question,
        "standalone_question": question,
        "route": "",
        "route_reason": "",
        "kpi_matches": [],
        "schema_tables": [],
        "schema": "",
        "examples": [],
        "plan": None,
        "plan_ms": 0.0,
        "attempt": 0,
        "attempts": [],
        "sql": None,
        "filters": [],
        "feedback": "",
        "verification": None,
        "execution_error": None,
        "df_records": [],
        "columns": [],
        "sanity": None,
        "answer_nl": None,
        "error": None,
        "trace": None,
    }
