"""Graph nodes (each one step of the agent) and the routing functions between them.

Every node takes the current ``AgentState`` and returns a partial update.
Routing functions only read state and name the next node(s).
"""
from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from . import prompts
from .config import MAX_RESULT_ROWS, RAW_ID_PREFIXES
from .context import AgentContext
from .database import build_schema_ddl, read_only_violation, run_query
from .llm import LLMConfigError, LLMError
from .schemas import QueryPlan, RouteDecision, SQLDraft, Verification
from .state import AgentState

logger = logging.getLogger(__name__)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _question(state: AgentState) -> str:
    return state.get("standalone_question") or state["question"]


def _json_safe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as plain Python values with NaN -> None (NaN is not valid JSON)."""
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


class AgentNodes:
    def __init__(self, ctx: AgentContext):
        self.ctx = ctx
        self.llm = ctx.llm
        self.settings = ctx.settings

    # ------------------------------------------------------------------ #
    # Conversation + routing
    # ------------------------------------------------------------------ #

    def contextualize(self, state: AgentState) -> dict:
        """Rewrite a follow-up ("now by platform") into a standalone question using thread memory."""
        history = state.get("history") or []
        question = state["question"]
        if not history:
            return {"standalone_question": question, "trace": ["contextualize:skipped"]}
        turns = history[-self.settings.history_turns:]
        transcript = "\n".join(
            f"Q: {t.get('question')}\n" + (f"SQL: {t['sql']}\n" if t.get("sql") else "") + f"A: {t.get('answer') or '-'}"
            for t in turns
        )
        try:
            rewritten = self.llm.invoke_text(prompts.CONTEXTUALIZE_PROMPT, history=transcript, question=question)
        except LLMError:
            rewritten = ""
        return {"standalone_question": rewritten or question, "trace": ["contextualize"]}

    def router(self, state: AgentState) -> dict:
        try:
            decision = self.llm.invoke_structured(prompts.ROUTER_PROMPT, RouteDecision, question=_question(state))
            route, reason = decision.route, decision.reason
        except Exception:
            route, reason = "SQL", "Fallback to SQL on error"
        return {"route": route, "route_reason": reason, "trace": [f"router:{route}"]}

    @staticmethod
    def route_after_router(state: AgentState) -> str | list[str]:
        if state.get("route") == "KPI":
            return "kpi_answer"
        # Fan out: schema RAG and few-shot retrieval are independent, run them in parallel.
        return ["schema_retriever", "example_retriever"]

    # ------------------------------------------------------------------ #
    # KPI branch (RAG over the KPI glossary)
    # ------------------------------------------------------------------ #

    def kpi_answer(self, state: AgentState) -> dict:
        question = _question(state)
        matches = self.ctx.kpi_retriever.search(question, self.settings.kpi_top_k)
        definitions = "\n".join(f"KPI Name: {m['name']}\nDefinition: {m['definition']}" for m in matches)
        try:
            answer = self.llm.invoke_text(prompts.KPI_ANSWER_PROMPT, definitions=definitions, question=question)
        except LLMConfigError:
            answer = "KPI explanation is temporarily unavailable."
        except LLMError as exc:
            answer = exc.public_message
        return {"kpi_matches": matches, "answer_nl": answer, "trace": ["kpi_answer"]}

    # ------------------------------------------------------------------ #
    # SQL branch: context gathering (runs in parallel)
    # ------------------------------------------------------------------ #

    def schema_retriever(self, state: AgentState) -> dict:
        seeds = self.ctx.schema_retriever.retrieve(_question(state), self.settings.schema_top_k)
        tables = self.ctx.schema_retriever.expand_with_foreign_keys(seeds)
        schema = build_schema_ddl(self.settings.db_path, tables)
        return {"schema_tables": tables, "schema": schema, "trace": ["schema_retriever"]}

    def example_retriever(self, state: AgentState) -> dict:
        examples = self.ctx.few_shot.retrieve(_question(state), self.settings.few_shot_k)
        return {"examples": examples, "trace": ["example_retriever"]}

    # ------------------------------------------------------------------ #
    # SQL branch: plan -> generate -> verify -> execute -> sanity loop
    # ------------------------------------------------------------------ #

    def planner(self, state: AgentState) -> dict:
        start = time.perf_counter()
        question = _question(state)
        try:
            plan = self.llm.invoke_structured(
                prompts.PLANNER_PROMPT, QueryPlan, schema=state.get("schema", ""), question=question
            ).model_dump()
        except Exception:
            plan = {"complexity": "SIMPLE", "plan": [{"step": 1, "description": question, "tables": []}],
                    "duration_math_needed": False, "duration_operation": None}
        return {"plan": plan, "plan_ms": _ms(start), "trace": ["planner"]}

    def sql_generator(self, state: AgentState) -> dict:
        attempt = state.get("attempt", 0) + 1
        attempts = list(state.get("attempts") or [])
        plan = state.get("plan") or {}
        plan_block = ""
        if plan.get("plan"):
            plan_block = "QUERY PLAN:\n" + "".join(
                f"  Step {s['step']}: {s['description']} ({', '.join(s.get('tables', []))})\n" for s in plan["plan"]
            )
        examples = state.get("examples") or []
        examples_block = ""
        if examples:
            examples_block = "EXAMPLES:\n" + "".join(
                f'Example {i}: "{ex["question"]}"\nSQL: {ex["sql"]}\n\n' for i, ex in enumerate(examples, 1)
            )
        feedback_block = ""
        if state.get("feedback"):
            feedback_block = (f"\n\nPREVIOUS ATTEMPT FAILED. FIX REQUIRED: {state['feedback']}"
                              f"\nPREVIOUS SQL:\n{state.get('sql') or '-'}")

        start = time.perf_counter()
        reset = {"verification": None, "execution_error": None, "df_records": [], "columns": [], "sanity": None}
        try:
            draft = self.llm.invoke_structured(
                prompts.SQL_GENERATOR_PROMPT, SQLDraft,
                schema=state.get("schema", ""), plan_block=plan_block, examples_block=examples_block,
                question=_question(state), feedback_block=feedback_block,
            )
            sql = (draft.sql or "").strip() or None
            filters, reason = draft.filters_applied, draft.reason
            error = None if sql else "The AI service returned an empty query."
        except LLMError as exc:
            sql, filters, reason, error = None, [], exc.public_message, exc.public_message
        except Exception:
            logger.exception("SQL generation failed unexpectedly")
            sql, filters, reason = None, [], "The AI service returned an invalid response."
            error = reason

        gen_ms = _ms(start)
        if sql is None:
            attempts.append({"attempt": attempt, "sql": None, "verdict": "GENERATION_FAILED",
                             "reason": reason, "gen_ms": gen_ms, "ver_ms": 0})
            return {**reset, "attempt": attempt, "attempts": attempts, "sql": None, "filters": [],
                    "error": error, "trace": [f"sql_generator:{attempt}:failed"]}

        attempts.append({"attempt": attempt, "sql": sql, "verdict": None, "reason": reason,
                         "fix_hint": "", "gen_ms": gen_ms, "ver_ms": 0})
        return {**reset, "attempt": attempt, "attempts": attempts, "sql": sql, "filters": filters,
                "feedback": "", "error": None, "trace": [f"sql_generator:{attempt}"]}

    @staticmethod
    def route_after_generation(state: AgentState) -> str:
        return "sql_verifier" if state.get("sql") else "finalize"

    def sql_verifier(self, state: AgentState) -> dict:
        sql = state["sql"]
        start = time.perf_counter()
        violation = read_only_violation(sql)
        if violation:  # deterministic guardrail, no LLM call needed
            verdict = {"verdict": "FAIL", "reason": violation,
                       "fix_hint": "Rewrite as a single read-only SELECT statement."}
        else:
            try:
                verdict = self.llm.invoke_structured(
                    prompts.VERIFIER_PROMPT, Verification,
                    schema=state.get("schema", ""), question=_question(state), sql=sql,
                ).model_dump()
            except Exception:
                verdict = {"verdict": "PASS", "reason": "Verifier unavailable; using generated SQL as-is.",
                           "fix_hint": ""}
        attempts = list(state.get("attempts") or [])
        attempts[-1] = {**attempts[-1], "verdict": verdict["verdict"], "reason": verdict["reason"],
                        "fix_hint": verdict.get("fix_hint", ""), "ver_ms": _ms(start)}
        update: dict[str, Any] = {"verification": verdict, "attempts": attempts,
                                  "trace": [f"sql_verifier:{verdict['verdict']}"]}
        if verdict["verdict"] == "FAIL":
            update["feedback"] = verdict.get("fix_hint") or verdict["reason"]
        return update

    def route_after_verification(self, state: AgentState) -> str:
        if (state.get("verification") or {}).get("verdict") == "PASS":
            return "executor"
        if state.get("attempt", 0) < self.settings.max_attempts:
            return "sql_generator"   # self-correct with the verifier's fix hint
        return "executor"            # out of retries: run the best attempt, flagged by sanity_checker

    def executor(self, state: AgentState) -> dict:
        start = time.perf_counter()
        attempts = list(state.get("attempts") or [])
        try:
            df = run_query(self.settings.db_path, state["sql"])
        except Exception as exc:
            message = str(exc)
            attempts[-1] = {**attempts[-1], "execution_error": message, "exec_ms": _ms(start)}
            return {"execution_error": message, "attempts": attempts,
                    "feedback": f"The SQL failed when executed against SQLite with error: {message}",
                    "trace": ["executor:error"]}
        attempts[-1] = {**attempts[-1], "row_count": len(df), "exec_ms": _ms(start)}
        return {"df_records": _json_safe_records(df), "columns": [str(c) for c in df.columns],
                "execution_error": None, "attempts": attempts, "trace": [f"executor:{len(df)}_rows"]}

    def route_after_execution(self, state: AgentState) -> str:
        if not state.get("execution_error"):
            return "sanity_checker"
        if state.get("attempt", 0) < self.settings.max_attempts:
            return "sql_generator"   # self-correct with the database error message
        return "finalize"

    def sanity_checker(self, state: AgentState) -> dict:
        """Deterministic checks on the result shape; some failures are worth another attempt."""
        df = pd.DataFrame(state.get("df_records") or [], columns=state.get("columns") or None)
        retryable, warning = False, None
        if (state.get("verification") or {}).get("verdict") == "FAIL":
            warning = "Max retries reached."
        elif df.empty:
            warning = "Query returned 0 rows. Check WHERE clauses for over-filtering."
        elif len(df) > MAX_RESULT_ROWS:
            retryable = True
            warning = f"Result exceeds {MAX_RESULT_ROWS:,} rows. Probable Cartesian JOIN. Add GROUP BY or check JOIN conditions."
        else:
            for col in df.columns:
                # pandas 3 stores text as the "str" dtype, older versions as object.
                if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
                    sample = str(df[col].iloc[0])
                    if sample.startswith(RAW_ID_PREFIXES):
                        retryable = True
                        warning = f"Column '{col}' contains raw IDs (e.g. {sample}). A dimension JOIN is missing."
                        break
        sanity = {"passed": warning is None, "warning": warning, "retryable": retryable}
        update: dict[str, Any] = {"sanity": sanity, "trace": [f"sanity_checker:{'pass' if sanity['passed'] else 'warn'}"]}
        if retryable:
            update["feedback"] = warning
        return update

    def route_after_sanity(self, state: AgentState) -> str:
        sanity = state.get("sanity") or {}
        if sanity.get("retryable") and state.get("attempt", 0) < self.settings.max_attempts:
            return "sql_generator"
        return "answer_synthesizer"

    # ------------------------------------------------------------------ #
    # Output
    # ------------------------------------------------------------------ #

    def answer_synthesizer(self, state: AgentState) -> dict:
        records = state.get("df_records") or []
        if not records:
            return {"answer_nl": None, "trace": ["answer_synthesizer:skipped"]}
        df = pd.DataFrame(records, columns=state.get("columns") or None)
        try:
            answer = self.llm.invoke_text(prompts.ANSWER_PROMPT, question=_question(state),
                                          row_count=len(df), data=df.head(5).to_string(index=False))
        except LLMConfigError:
            answer = "Summary is temporarily unavailable."
        except LLMError as exc:
            answer = exc.public_message
        return {"answer_nl": answer, "trace": ["answer_synthesizer"]}

    def finalize(self, state: AgentState) -> dict:
        update: dict[str, Any] = {"trace": ["finalize"]}
        if state.get("route") != "KPI" and not state.get("error") and state.get("execution_error"):
            update["error"] = state["execution_error"]
        update["history"] = [{
            "question": state["question"],
            "standalone_question": _question(state),
            "route": state.get("route"),
            "sql": state.get("sql") if state.get("route") != "KPI" else None,
            "answer": state.get("answer_nl"),
        }]
        return update
