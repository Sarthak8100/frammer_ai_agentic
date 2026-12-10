"""Command line entry point.

    python -m gc_agentic "Which channel uploaded the most videos?"
    python -m gc_agentic --chat              # multi-turn session with thread memory
    python -m gc_agentic --graph             # print the graph as Mermaid
"""
from __future__ import annotations

import argparse
import json
import uuid


def _print_result(payload: dict) -> None:
    print(f"\n[{payload['route']}] {payload.get('route_reason') or ''}")
    if payload.get("standalone_question") and payload["standalone_question"] != payload["question"]:
        print(f"Interpreted as: {payload['standalone_question']}")
    if payload.get("sql"):
        print(f"\nSQL:\n{payload['sql']}")
    rows = payload.get("df_records") or []
    if rows:
        print(f"\n{len(rows)} row(s); first {min(len(rows), 10)}:")
        for row in rows[:10]:
            print("  ", row)
    if payload.get("answer_nl"):
        print(f"\nAnswer: {payload['answer_nl']}")
    if payload.get("error"):
        print(f"\nError: {payload['error']}")
    sanity = payload.get("sanity") or {}
    if sanity.get("warning"):
        print(f"Warning: {sanity['warning']}")
    print(f"\nTrace: {' -> '.join(payload.get('trace') or [])}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gc_agentic", description="LangGraph text-to-SQL agent for Frammer analytics")
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--chat", action="store_true", help="Interactive session with conversation memory")
    parser.add_argument("--graph", action="store_true", help="Print the agent graph as Mermaid and exit")
    parser.add_argument("--json", action="store_true", help="Print the raw JSON payload")
    args = parser.parse_args(argv)

    from .service import get_pipeline

    pipeline = get_pipeline()
    if args.graph:
        print(pipeline.stateless.get_graph().draw_mermaid())
        return

    if args.chat:
        thread_id = str(uuid.uuid4())
        print("Ask questions about the Frammer data. Follow-ups use earlier answers. Ctrl+C or 'exit' to quit.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                _print_result(pipeline.run(question, thread_id=thread_id))
        return

    if not args.question:
        parser.error("give a question, or use --chat / --graph")
    payload = pipeline.run(args.question)
    print(json.dumps(payload, indent=2, default=str)) if args.json else _print_result(payload)


if __name__ == "__main__":
    main()
