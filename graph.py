"""Wires the nodes into a LangGraph ``StateGraph``.

    START -> contextualize -> router
        router --KPI--> kpi_answer -> finalize -> END
        router --SQL--> [schema_retriever || example_retriever] -> planner -> sql_generator
        sql_generator --no SQL--> finalize
        sql_generator -> sql_verifier
        sql_verifier --PASS / out of retries--> executor
        sql_verifier --FAIL, retries left-----> sql_generator      (self-correction)
        executor --DB error, retries left-----> sql_generator      (self-correction)
        executor --DB error, out of retries---> finalize
        executor -> sanity_checker
        sanity_checker --raw IDs / cartesian, retries left--> sql_generator
        sanity_checker -> answer_synthesizer -> finalize -> END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .context import AgentContext
from .nodes import AgentNodes
from .state import AgentState


def build_graph(ctx: AgentContext, checkpointer=None):
    n = AgentNodes(ctx)
    g = StateGraph(AgentState)

    g.add_node("contextualize", n.contextualize)
    g.add_node("router", n.router)
    g.add_node("kpi_answer", n.kpi_answer)
    g.add_node("schema_retriever", n.schema_retriever)
    g.add_node("example_retriever", n.example_retriever)
    g.add_node("planner", n.planner)
    g.add_node("sql_generator", n.sql_generator)
    g.add_node("sql_verifier", n.sql_verifier)
    g.add_node("executor", n.executor)
    g.add_node("sanity_checker", n.sanity_checker)
    g.add_node("answer_synthesizer", n.answer_synthesizer)
    g.add_node("finalize", n.finalize)

    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "router")
    g.add_conditional_edges("router", n.route_after_router,
                            ["kpi_answer", "schema_retriever", "example_retriever"])
    g.add_edge("kpi_answer", "finalize")

    # Join: planner waits until both parallel retrievers have finished.
    g.add_edge(["schema_retriever", "example_retriever"], "planner")
    g.add_edge("planner", "sql_generator")

    g.add_conditional_edges("sql_generator", n.route_after_generation, ["sql_verifier", "finalize"])
    g.add_conditional_edges("sql_verifier", n.route_after_verification, ["executor", "sql_generator"])
    g.add_conditional_edges("executor", n.route_after_execution,
                            ["sanity_checker", "sql_generator", "finalize"])
    g.add_conditional_edges("sanity_checker", n.route_after_sanity, ["answer_synthesizer", "sql_generator"])
    g.add_edge("answer_synthesizer", "finalize")
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer)
