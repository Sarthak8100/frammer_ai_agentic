"""Long-lived resources the agent's nodes depend on (injected, so tests can swap them)."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .database import ensure_database
from .llm import GeminiLLM, LLMClient
from .retrieval import FewShotRetriever, KPIRetriever, SchemaRetriever


@dataclass
class AgentContext:
    settings: Settings
    llm: LLMClient
    schema_retriever: SchemaRetriever
    kpi_retriever: KPIRetriever
    few_shot: FewShotRetriever

    @classmethod
    def create(cls, settings: Settings | None = None, llm: LLMClient | None = None) -> "AgentContext":
        settings = settings or Settings.from_env()
        ensure_database(settings.db_path, settings.data_dir)
        return cls(
            settings=settings,
            llm=llm or GeminiLLM(settings.api_keys, settings.model),
            schema_retriever=SchemaRetriever(settings.db_path, chroma_path=settings.chroma_path,
                                             use_chroma=settings.use_chroma),
            kpi_retriever=KPIRetriever(chroma_path=settings.chroma_path, use_chroma=settings.use_chroma),
            few_shot=FewShotRetriever(settings.few_shot_path),
        )
