"""Retrievers used by the agent's tools: schema RAG, KPI RAG and BM25 few-shot."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from pathlib import Path
from typing import Protocol

from .config import FK_MAP, KPI_DEFINITIONS, TABLE_DESCRIPTIONS
from .database import table_columns

logger = logging.getLogger(__name__)


def _tokens(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


# --------------------------------------------------------------------------- #
# Vector store abstraction (Chroma when available, keyword overlap otherwise)
# --------------------------------------------------------------------------- #

class DocumentIndex(Protocol):
    def search(self, query: str, k: int) -> list[tuple[str, str]]:
        """Return up to ``k`` (id, document) pairs, best first."""


class KeywordIndex:
    """Dependency-free fallback: ranks documents by token overlap."""

    def __init__(self, ids: list[str], docs: list[str]):
        self._rows = [(doc_id, doc, set(_tokens(doc))) for doc_id, doc in zip(ids, docs)]

    def search(self, query: str, k: int) -> list[tuple[str, str]]:
        q = set(_tokens(query))
        ranked = sorted(self._rows, key=lambda row: len(q & row[2]), reverse=True)
        return [(doc_id, doc) for doc_id, doc, _ in ranked[:k]]


class ChromaIndex:
    def __init__(self, collection):
        self._collection = collection

    def search(self, query: str, k: int) -> list[tuple[str, str]]:
        res = self._collection.query(query_texts=[query], n_results=k)
        ids = res["ids"][0] if res.get("ids") else []
        docs = res["documents"][0] if res.get("documents") else []
        return list(zip(ids, docs))


_CHROMA_CLIENTS: dict[str, object] = {}
_CHROMA_LOCK = threading.Lock()


def build_index(name: str, ids: list[str], docs: list[str], *, chroma_path: Path, use_chroma: bool,
                recreate: bool = False) -> DocumentIndex:
    """Build a semantic index, degrading to keyword search if Chroma is unusable."""
    if use_chroma and ids:
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            with _CHROMA_LOCK:
                key = str(chroma_path)
                if key not in _CHROMA_CLIENTS:
                    _CHROMA_CLIENTS[key] = chromadb.PersistentClient(path=key)
                client = _CHROMA_CLIENTS[key]
                if recreate:
                    try:
                        client.delete_collection(name)
                    except Exception:
                        pass
                collection = client.get_or_create_collection(
                    name, embedding_function=embedding_functions.DefaultEmbeddingFunction()
                )
                collection.upsert(documents=docs, ids=ids)
            return ChromaIndex(collection)
        except Exception as exc:  # missing package, offline embedding download, etc.
            logger.warning("Chroma unavailable for %s (%s); using keyword index", name, type(exc).__name__)
    return KeywordIndex(ids, docs)


# --------------------------------------------------------------------------- #
# Schema retrieval + foreign-key graph expansion
# --------------------------------------------------------------------------- #

class SchemaRetriever:
    def __init__(self, db_path: Path, *, chroma_path: Path, use_chroma: bool):
        columns = table_columns(db_path)
        ids, docs = [], []
        for table, desc in TABLE_DESCRIPTIONS.items():
            cols = columns.get(table)
            ids.append(table)
            docs.append(f"{table}: {desc}\nColumns: {', '.join(cols)}" if cols else f"{table}: {desc}")
        self._index = build_index("gc_schema_rag", ids, docs, chroma_path=chroma_path, use_chroma=use_chroma)

    def retrieve(self, question: str, k: int) -> list[str]:
        return [doc_id for doc_id, _ in self._index.search(question, k)]

    @staticmethod
    def expand_with_foreign_keys(seed_tables: list[str]) -> list[str]:
        """Close the table set over the FK graph so every needed JOIN target is present."""
        expanded = set(seed_tables)
        changed = True
        while changed:
            changed = False
            for fact_table, refs in FK_MAP.items():
                for ref_table, _ in refs.values():
                    if ref_table in expanded and fact_table not in expanded:
                        expanded.add(fact_table)
                        changed = True
                    if fact_table in expanded and ref_table not in expanded:
                        expanded.add(ref_table)
                        changed = True
        return sorted(expanded)


# --------------------------------------------------------------------------- #
# KPI glossary retrieval (built-in + user-saved custom KPIs)
# --------------------------------------------------------------------------- #

class KPIRetriever:
    def __init__(self, *, chroma_path: Path, use_chroma: bool):
        self._chroma_path = chroma_path
        self._use_chroma = use_chroma
        self._fingerprint: str | None = None
        self._index: DocumentIndex | None = None
        self._lock = threading.Lock()
        self.sync([])

    def sync(self, saved_kpis: list[tuple[str, str]] | None) -> None:
        """Merge built-in and saved KPIs; rebuild the index only when the set changes.

        Rebuilding (rather than upserting) means KPIs deleted by users disappear too.
        """
        merged: dict[str, tuple[str, str]] = {}
        for name, definition in list(KPI_DEFINITIONS.items()) + list(saved_kpis or []):
            key = (name or "").strip().lower()
            if key and key not in merged:
                merged[key] = (name.strip(), (definition or "").strip())
        items = list(merged.values())
        fingerprint = hashlib.sha1(json.dumps(items).encode()).hexdigest()
        with self._lock:
            if fingerprint == self._fingerprint:
                return
            ids = [name for name, _ in items]
            docs = [f"KPI Name: {name}\nDefinition: {definition}" for name, definition in items]
            self._index = build_index("gc_kpi_rag", ids, docs, chroma_path=self._chroma_path,
                                      use_chroma=self._use_chroma, recreate=True)
            self._fingerprint = fingerprint

    def search(self, question: str, k: int) -> list[dict[str, str]]:
        matches = []
        for name, doc in self._index.search(question, k):
            definition = doc.split("Definition:", 1)[1].strip() if "Definition:" in doc else doc
            matches.append({"name": name, "definition": definition})
        return matches


# --------------------------------------------------------------------------- #
# BM25 few-shot example retrieval
# --------------------------------------------------------------------------- #

class FewShotRetriever:
    """Okapi BM25 over example questions; the index is built once at startup."""

    def __init__(self, path: Path, k1: float = 1.5, b: float = 0.75):
        self.examples: list[dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        self._k1, self._b = k1, b
        self._docs = [_tokens(ex.get("question", "")) for ex in self.examples]
        n = len(self._docs)
        self._avgdl = sum(len(d) for d in self._docs) / max(n, 1)
        df: dict[str, int] = {}
        for doc in self._docs:
            for word in set(doc):
                df[word] = df.get(word, 0) + 1
        self._idf = {w: math.log((n - f + 0.5) / (f + 0.5) + 1) for w, f in df.items()}

    def _score(self, query_tokens: list[str], doc: list[str]) -> float:
        freq: dict[str, int] = {}
        for word in doc:
            freq[word] = freq.get(word, 0) + 1
        norm = self._k1 * (1 - self._b + self._b * len(doc) / max(self._avgdl, 1))
        return sum(
            self._idf[w] * freq.get(w, 0) * (self._k1 + 1) / (freq.get(w, 0) + norm)
            for w in query_tokens if w in self._idf
        )

    def retrieve(self, question: str, k: int) -> list[dict]:
        if len(self.examples) <= k:
            return list(self.examples)
        q = _tokens(question)
        scores = [self._score(q, doc) for doc in self._docs]
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.examples[i] for i in top]
