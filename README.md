# gc_agentic: LangGraph text-to-SQL agent

An agentic rewrite of the natural-language analytics pipeline in `app/nlp/pipeline.py`, built on
LangGraph and LangChain. It answers questions about the Frammer video-pipeline data in one of two ways:
- by writing and running SQL against the SQLite warehouse;
- by explaining KPIs from the KPI glossary.

The existing `app/` code is untouched. This package returns the **same JSON shape** as
`/nlp-pipeline/query`, so the current frontend can use it without changes.

## Graph

```mermaid
graph TD
    START([start]) --> contextualize
    contextualize --> router
    router -- KPI --> kpi_answer --> finalize
    router -- SQL --> schema_retriever & example_retriever
    schema_retriever --> planner
    example_retriever --> planner
    planner --> sql_generator
    sql_generator -- no SQL --> finalize
    sql_generator --> sql_verifier
    sql_verifier -- PASS / out of retries --> executor
    sql_verifier -- FAIL, retries left --> sql_generator
    executor -- DB error, retries left --> sql_generator
    executor -- DB error, out of retries --> finalize
    executor --> sanity_checker
    sanity_checker -- raw IDs / cartesian, retries left --> sql_generator
    sanity_checker --> answer_synthesizer --> finalize
    finalize --> END([end])
```

Print the live version with `python -m gc_agentic --graph`.

| Node | Kind | What it does |
|---|---|---|
| `contextualize` | LLM | Rewrites a follow-up ("now by platform") into a standalone question using the thread's memory. Skipped on the first turn. |
| `router` | LLM, structured | Picks `SQL` or `KPI` (`RouteDecision`). Falls back to SQL on error. |
| `kpi_answer` | RAG + LLM | Retrieves KPI definitions (built-in and the user's saved KPIs) and answers from them only. |
| `schema_retriever` | RAG | Vector search for relevant tables, closed over the foreign-key graph, rendered as DDL. Runs **in parallel** with the next node. |
| `example_retriever` | BM25 | Top-k few-shot question/SQL pairs from `few_shot_examples.json`. |
| `planner` | LLM, structured | Query plan (`QueryPlan`): complexity, steps, whether duration math is needed. |
| `sql_generator` | LLM, structured | Writes SQL (`SQLDraft`). On retries it receives the previous SQL and the reason it was rejected. |
| `sql_verifier` | guardrail + LLM | Rejects anything other than a single SELECT without calling the LLM, then has the LLM review the SQL (`Verification`). |
| `executor` | tool | Runs the SQL on a **read-only** SQLite connection. |
| `sanity_checker` | rules | Flags empty results, results over 20k rows (probable Cartesian join) and raw surrogate IDs (missing dimension join). |
| `answer_synthesizer` | LLM | One-sentence insight from the first rows. |
| `finalize` | memory | Appends the turn to the thread's history. |

## What changed compared with `app/nlp/pipeline.py`

| Before (hand-rolled) | Now |
|---|---|
| A `for` loop that retries only when the verifier fails | Explicit graph cycles. The generator also retries on **SQLite errors** and **sanity failures** (raw IDs, Cartesian joins), each time with the specific feedback. |
| Schema RAG and few-shot retrieval run one after the other | They run in parallel (fan-out/fan-in). |
| `json.loads(resp.text)` inside try/except | `with_structured_output(PydanticModel)`, which returns typed, validated outputs. |
| Hand-rolled API-key rotation loop | One `ChatGoogleGenerativeAI` client per key, chained with `Runnable.with_fallbacks`, starting from the next key on each call. |
| Stateless: every question stands alone | Per-thread memory through a LangGraph checkpointer, so follow-up questions work. |
| Generated SQL runs on a writable connection | Read-only connection plus a guard that allows a single SELECT/WITH only. |
| Results only at the end | `stream()` and an SSE endpoint emit an event as each node finishes. |
| Per-step timings collected by hand | Still recorded, and every node and LLM call is traced in LangSmith once tracing is turned on. |
| `_generate_content` copied into three files | One `llm.py`. Nodes depend on a small `LLMClient` protocol, so tests use a scripted fake. |
| NaN in a result breaks the JSON response | NaN becomes `null`. |
| Raw-ID check uses `dtype == object` (stops working on pandas 3) | Uses a dtype check that works on pandas 2 and 3. |

The prompts, KPI glossary, schema descriptions, FK/PK maps, BM25 ranking and duration-math rules are
carried over unchanged.

## Layout

```
gc_agentic/
  config.py      domain knowledge (tables, KPIs, FK/PK maps) and Settings from env vars
  database.py    builds SQLite from data/*.csv, schema DDL, read-only query execution
  retrieval.py   schema RAG + FK expansion, KPI RAG, BM25 few-shot (Chroma, or a keyword fallback)
  llm.py         Gemini through LangChain with key fallbacks; LLMClient protocol
  schemas.py     Pydantic models for structured LLM outputs
  prompts.py     ChatPromptTemplates for every LLM node
  state.py       AgentState TypedDict and its reducers
  nodes.py       node functions and routing functions
  graph.py       StateGraph wiring
  context.py     AgentContext: injected resources (settings, llm, retrievers)
  service.py     AgenticPipeline.run/stream, execute_pipeline() drop-in, response shaping
  api.py         FastAPI router (/agentic-pipeline/query and /query/stream)
  cli.py         python -m gc_agentic
  tests/         graph tests with a fake LLM (no key or network needed)
```

## Setup

```bash
pip install -r gc_agentic/requirements.txt
```

Use the same `.env` as the main app, at the repo root:

```
GEMINI_API_KEYS=key1,key2        # or GEMINI_API_KEY=...
# optional
GC_AGENTIC_MODEL=gemini-2.5-flash
GC_AGENTIC_MAX_RETRIES=2
GC_AGENTIC_DB_PATH=./frammer_analytics.db   # built from data/*.csv on first run
GC_AGENTIC_DISABLE_CHROMA=1                 # use keyword retrieval instead of embeddings
LANGSMITH_TRACING=true                      # optional: trace every node and LLM call
LANGSMITH_API_KEY=...
```

## Usage

Run every command from the repo root.

```bash
python -m gc_agentic "Which channel uploaded the most videos?"
python -m gc_agentic --chat      # multi-turn; follow-ups use earlier answers
python -m gc_agentic --graph     # Mermaid diagram of the graph
```

From Python:

```python
from gc_agentic import execute_pipeline            # same signature as app.nlp.pipeline
result = execute_pipeline("Top 5 platforms by billable publishes")
result = execute_pipeline("and for last quarter?", thread_id="user-42")   # follow-up
```

### In the FastAPI app and the frontend

`app/main.py` mounts the router when its dependencies are installed:

```
POST   /api/v1/agentic-pipeline/query          {"query": "...", "thread_id": "optional"}
POST   /api/v1/agentic-pipeline/query/stream   Server-Sent Events, one per node
DELETE /api/v1/agentic-pipeline/threads/{id}   forget a conversation
```

The NLP page (`frontend/src/app/nlp-pipeline/page.tsx`) calls `/agentic-pipeline/query` with its
`thread_id`. If the backend returns 404 because the agentic pipeline isn't installed, it falls back
to the original `/nlp-pipeline/query`, without memory.

## Tests

```bash
python -m pytest gc_agentic/tests -q
```

The tests cover:
- the KPI branch;
- the SQL happy path, including the parallel fan-out;
- verifier-driven retry, checking that the fix hint reaches the generator;
- self-correction after a SQLite error;
- retry when the result contains raw IDs;
- the best-effort result when retries run out;
- blocked write statements;
- follow-up questions with thread memory;
- behaviour when no API key is set;
- streaming.

## Chat memory

Follow-up questions ("now break that down by platform") work because the agent stores each
conversation under a `thread_id`.

| Piece | Where |
|---|---|
| Thread id | Created by the frontend, kept in `localStorage`, sent with every question. A page reload keeps the same chat. |
| Conversation history | Postgres (`PostgresSaver`) when `GC_AGENTIC_CHECKPOINT_URL`, `SYNC_DATABASE_URL` or `DATABASE_URL` points to Postgres. It survives server restarts and is shared by all workers. The tables are created automatically on first start. |
| Fallback | In-process `MemorySaver` when no Postgres URL is set, or Postgres can't be reached. Memory then lasts until the server restarts. `GC_AGENTIC_MEMORY=memory` forces this. |
| "New chat" button | Calls `DELETE /agentic-pipeline/threads/{id}` and starts a fresh id. |

One checkpoint is saved per question (`durability="exit"`), not one per node. It includes that
question's result rows, so a thread that runs many very large queries will take up space. Add a
periodic cleanup of old threads if that becomes a problem.

## Production notes

- The verifier fails open: if the verifier LLM call errors, the SQL is accepted, as in the original
  pipeline. The read-only connection is the hard safety boundary.
