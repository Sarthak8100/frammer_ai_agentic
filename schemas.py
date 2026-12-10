"""Typed LLM outputs. Used with ``with_structured_output`` instead of hand-parsed JSON."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["SQL", "KPI"] = Field(
        description="SQL for data/number/metric questions answered from the database; "
                    "KPI for definitions or explanations of a KPI term."
    )
    reason: str = Field(description="One short sentence justifying the route.")


class PlanStep(BaseModel):
    step: int
    description: str
    tables: list[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    complexity: Literal["SIMPLE", "MULTI_STEP"] = Field(
        description="SIMPLE: one fact table plus its dimensions. MULTI_STEP: 2+ fact tables or a CTE."
    )
    plan: list[PlanStep]
    duration_math_needed: bool = False
    duration_operation: Optional[Literal["SUM", "AVG", "MAX"]] = None


class SQLDraft(BaseModel):
    sql: str = Field(description="A single valid SQLite SELECT (or WITH ... SELECT) statement.")
    filters_applied: list[str] = Field(default_factory=list, description="Human-readable filters/groupings used.")
    reason: str = Field(default="", description="Short explanation of the query logic.")


class Verification(BaseModel):
    verdict: Literal["PASS", "FAIL"]
    reason: str
    fix_hint: str = Field(default="", description="Concrete instruction to fix the SQL when verdict is FAIL.")
