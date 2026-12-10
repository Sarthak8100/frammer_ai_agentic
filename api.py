"""FastAPI router for the agentic pipeline.

Mount it in ``app/main.py`` next to the existing router:

    from gc_agentic.api import router as agentic_router
    app.include_router(agentic_router, prefix=API_PREFIX)   # "/api/v1", like the other routers

Endpoints:
    POST /agentic-pipeline/query          -> same JSON as /nlp-pipeline/query (+ trace, thread_id)
    POST /agentic-pipeline/query/stream   -> Server-Sent Events, one event per graph node
    DELETE /agentic-pipeline/threads/{id} -> forget a conversation's memory
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .service import get_pipeline

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agentic-pipeline", tags=["Agentic NLP Pipeline (LangGraph)"])


class AgenticQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    thread_id: Optional[str] = Field(default=None, description="Reuse to ask follow-up questions in one conversation.")


async def _load_saved_kpis() -> list[tuple[str, str]]:
    """Custom KPIs live in the main app's Postgres database; skip them if it is unavailable."""
    try:
        from sqlalchemy import select

        from app.database import get_session_factory
        from app.models.custom_kpi import CustomKPI
    except Exception:
        return []
    try:
        async with get_session_factory()() as db:
            rows = (await db.execute(
                select(CustomKPI.name, CustomKPI.description)
                .order_by(CustomKPI.updated_at.desc(), CustomKPI.id.desc())
            )).all()
        return [(str(name), str(desc or "")) for name, desc in rows]
    except Exception:
        logger.warning("Could not load custom KPIs; continuing with built-in KPIs only", exc_info=True)
        return []


@router.post("/query")
async def agentic_query(body: AgenticQueryRequest) -> dict[str, Any]:
    saved_kpis = await _load_saved_kpis()
    try:
        pipeline = await run_in_threadpool(get_pipeline)
        return await run_in_threadpool(pipeline.run, body.query, saved_kpis, body.thread_id)
    except Exception as exc:
        logger.exception("Agentic pipeline failed")
        raise HTTPException(status_code=500,
                            detail="The NLP pipeline is temporarily unavailable. Please try again shortly.") from exc


@router.delete("/threads/{thread_id}", status_code=204)
async def delete_thread(thread_id: str) -> None:
    """Forget a conversation's memory (called when the user starts a new chat)."""
    try:
        pipeline = await run_in_threadpool(get_pipeline)
        await run_in_threadpool(pipeline.delete_thread, thread_id)
    except Exception as exc:
        logger.exception("Could not delete thread")
        raise HTTPException(status_code=500, detail="Could not clear the conversation.") from exc


@router.post("/query/stream")
async def agentic_query_stream(body: AgenticQueryRequest) -> StreamingResponse:
    saved_kpis = await _load_saved_kpis()
    pipeline = await run_in_threadpool(get_pipeline)

    def events():
        try:
            for event in pipeline.stream(body.query, saved_kpis, body.thread_id):
                yield f"event: {event['event']}\ndata: {json.dumps(event, default=str)}\n\n"
        except Exception:
            logger.exception("Agentic pipeline stream failed")
            yield 'event: error\ndata: {"detail": "The NLP pipeline is temporarily unavailable."}\n\n'

    return StreamingResponse(iterate_in_threadpool(events()), media_type="text/event-stream")
