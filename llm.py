"""Gemini access through LangChain, with API-key rotation via ``with_fallbacks``."""
from __future__ import annotations

import itertools
import logging
import threading
from typing import Protocol, TypeVar

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    def __init__(self, public_message: str):
        super().__init__(public_message)
        self.public_message = public_message


class LLMConfigError(LLMError):
    """No API key configured."""


class LLMServiceError(LLMError):
    """The provider failed on every key, or returned an unusable response."""


class LLMClient(Protocol):
    """What the graph nodes need from a model. Lets tests inject a fake."""

    def invoke_structured(self, prompt: ChatPromptTemplate, schema: type[T], /, **variables) -> T: ...

    def invoke_text(self, prompt: ChatPromptTemplate, /, **variables) -> str: ...


_RATE_LIMIT_MARKERS = ("429", "rate limit", "too many requests", "resource_exhausted", "quota", "retry_delay")


def _public_message(exc: Exception) -> str:
    if any(marker in str(exc).lower() for marker in _RATE_LIMIT_MARKERS):
        return "The AI service is temporarily busy. Please try again in a moment."
    return "The AI service is temporarily unavailable. Please try again shortly."


class GeminiLLM:
    """One ChatGoogleGenerativeAI client per key.

    Each call starts from the next key (round-robin, spreading quota) and falls back
    through the remaining keys using LangChain's ``Runnable.with_fallbacks``.
    """

    def __init__(self, api_keys: tuple[str, ...], model: str, temperature: float = 0.0, timeout: float = 60.0):
        self._keys = list(api_keys)
        self._model = model
        self._temperature = temperature
        self._timeout = timeout
        self._clients: dict[str, object] = {}
        self._rotation = itertools.count()
        self._lock = threading.Lock()

    def _ordered_clients(self) -> list:
        if not self._keys:
            raise LLMConfigError("Gemini API keys are not configured. Set GEMINI_API_KEYS or GEMINI_API_KEY.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        with self._lock:
            start = next(self._rotation) % len(self._keys)
            for key in self._keys:
                if key not in self._clients:
                    self._clients[key] = ChatGoogleGenerativeAI(
                        model=self._model,
                        google_api_key=key,
                        temperature=self._temperature,
                        timeout=self._timeout,
                        max_retries=1,
                    )
        order = self._keys[start:] + self._keys[:start]
        return [self._clients[key] for key in order]

    @staticmethod
    def _chain(runnables: list[Runnable]) -> Runnable:
        primary, *fallbacks = runnables
        return primary.with_fallbacks(fallbacks) if fallbacks else primary

    def _invoke(self, chain: Runnable, variables: dict, label: str):
        try:
            return chain.invoke(variables, config={"run_name": label})
        except LLMError:
            raise
        except Exception as exc:
            logger.warning("Gemini call %s failed on all keys: %s", label, type(exc).__name__)
            raise LLMServiceError(_public_message(exc)) from exc

    def invoke_structured(self, prompt: ChatPromptTemplate, schema: type[T], /, **variables) -> T:
        chain = self._chain([prompt | client.with_structured_output(schema) for client in self._ordered_clients()])
        result = self._invoke(chain, variables, schema.__name__)
        if result is None:
            raise LLMServiceError("The AI service returned an invalid response.")
        return result if isinstance(result, schema) else schema.model_validate(result)

    def invoke_text(self, prompt: ChatPromptTemplate, /, **variables) -> str:
        chain = self._chain([prompt | client | StrOutputParser() for client in self._ordered_clients()])
        return str(self._invoke(chain, variables, "text")).strip()
