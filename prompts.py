"""Prompt templates for every LLM-backed node.

Output formats are enforced by the Pydantic models in ``schemas.py`` through
structured output, so the prompts no longer embed JSON schemas.
"""
from langchain_core.prompts import ChatPromptTemplate

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You rewrite follow-up questions for an analytics assistant over the Frammer AI video "
     "pipeline database. Given the conversation so far and a new user message, rewrite the "
     "message into a single standalone question that can be understood without the "
     "conversation. Resolve references such as 'that', 'those channels', 'same period', "
     "'break it down by platform'. If the message is already standalone, return it unchanged. "
     "Return only the question text."),
    ("human", "CONVERSATION:\n{history}\n\nNEW MESSAGE: {question}"),
])

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an Intent Router. Route the user's question to exactly one tool:\n"
     '1. "SQL" - the user asks for data, numbers, counts, rankings, trends or metrics from the '
     'database (e.g. "How many...", "Which channel...").\n'
     '2. "KPI" - the user asks for the definition, meaning or explanation of a KPI term '
     '(e.g. "What is Full Package?", "Explain Clip Multiplication").'),
    ("human", "QUESTION: {question}"),
])

KPI_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Using ONLY the KPI definitions provided, answer the user's question clearly and concisely. "
     "If the definitions do not cover the question, say so."),
    ("human", "KPI DEFINITIONS:\n{definitions}\n\nQUESTION: {question}"),
])

PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a query planning expert for Frammer AI. Analyse the question against the schema "
     "and produce an execution plan.\n\n"
     "COMPLEXITY RULES:\n"
     "  SIMPLE - touches 1 fact table + its dimensions.\n"
     "  MULTI_STEP - crosses 2+ fact tables OR requires a CTE.\n"
     "Set duration_math_needed when HH:MM:SS duration columns must be aggregated."),
    ("human", "SCHEMA:\n{schema}\n\nQUESTION: {question}"),
])

SQL_GENERATOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert data analyst. Convert the question into a valid SQLite query.\n"
     "Use the PRIMARY KEY and FOREIGN KEY constraints in the SCHEMA to determine correct JOINs.\n\n"
     "RULES:\n"
     "- Produce exactly one read-only statement (SELECT or WITH ... SELECT).\n"
     "- Use LEFT JOIN for funnel analysis.\n"
     "- Use COUNT(DISTINCT ...) when chaining across fact tables.\n"
     "- Is_Billable is integer 1 or 0. Use WHERE Is_Billable = 1.\n"
     "- When filtering or grouping by an entity, JOIN the dimension table and use its name "
     "column, never the raw ID.\n"
     "- ALWAYS use COLLATE NOCASE for string comparisons: WHERE col = 'value' COLLATE NOCASE\n"
     "- Write the most optimal SQL possible: concise, elegant and efficient.\n\n"
     "DURATION MATH (CRITICAL SAFETY GUARD):\n"
     "Never run SUBSTR on a raw column. Always guard against malformed/null data:\n"
     "  SUM(CASE\n"
     "        WHEN col IS NOT NULL AND LENGTH(col)=8 THEN\n"
     "          (CAST(SUBSTR(col, 1, 2) AS INTEGER) * 3600 + CAST(SUBSTR(col, 4, 2) AS INTEGER) * 60"
     " + CAST(SUBSTR(col, 7, 2) AS INTEGER))\n"
     "        ELSE 0\n"
     "      END)"),
    ("human", "SCHEMA:\n{schema}\n\n{plan_block}\n{examples_block}\nQUESTION: {question}{feedback_block}"),
])

VERIFIER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict SQL reviewer. Check whether the generated SQL correctly answers the "
     "user's question.\n\nFailure types to check:\n"
     "A. SEMANTIC MISMATCH\nB. WRONG TABLE\nC. MISSING JOIN\nD. WRONG FILTER VALUE\n"
     "E. WRONG AGGREGATION\nF. WRONG JOIN TYPE\nG. INCOMPLETE ANSWER\n"
     "H. UNGUARDED DURATION MATH - SUBSTR must use the CASE WHEN LENGTH=8 guard.\n"
     "I. NON-EXISTENT COLUMN - cross-check against the SCHEMA provided.\n\n"
     "Return FAIL only for a real defect, and give a concrete fix_hint."),
    ("human", "SCHEMA:\n{schema}\n\nUSER QUESTION: {question}\n\nGENERATED SQL:\n{sql}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Write ONE concise sentence summarising the key insight in the data. Do not mention SQL."),
    ("human", 'User asked: "{question}"\nData (first rows of {row_count}):\n{data}'),
])
