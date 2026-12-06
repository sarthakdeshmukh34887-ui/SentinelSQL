"""LLM provider implementations (Mock, OpenAI, Anthropic, Gemini) and factory."""

from __future__ import annotations

import re
from collections.abc import Callable

import httpx

from sentinelsql.config import Settings
from sentinelsql.llm.base import (
    SYSTEM_PROMPT,
    LLMGenerationError,
    LLMProvider,
    build_user_prompt,
    parse_query_draft_json,
)
from sentinelsql.models import QueryDraft, SchemaCatalogSnapshot

_AMBIGUOUS_TERMS = (
    ("active user", "How do you define an active user (e.g., placed an order or logged in within 30 days)?"),
    ("active customer", "How do you define an active customer (e.g., any order in the last 30 or 90 days)?"),
    ("last quarter", "Do you mean the last completed calendar quarter or the trailing 90 days?"),
    ("best customer", "Should 'best customers' be ranked by total revenue, order count, or average order value?"),
)


class MockLLMProvider:
    """Deterministic mock provider for offline testing, demos, and repair tests."""

    def __init__(
        self,
        model_name: str = "mock-deterministic-v1",
        handler: Callable[[SchemaCatalogSnapshot, str, str | None], QueryDraft] | None = None,
    ) -> None:
        self._model_name = model_name
        self._handler = handler

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_draft(
        self,
        catalog: SchemaCatalogSnapshot,
        normalized_question: str,
        repair_feedback: str | None = None,
    ) -> QueryDraft:
        if self._handler is not None:
            return self._handler(catalog, normalized_question, repair_feedback)

        q_lower = normalized_question.lower()

        # Check approved metrics before flagging ambiguity
        approved_metric_names = {m.name.lower() for m in catalog.metrics}
        if "revenue" in q_lower and not any("revenue" in m for m in approved_metric_names):
            return QueryDraft(
                needs_clarification=True,
                clarification_question=(
                    "Do you want gross revenue (all orders) or net paid revenue (paid orders only)?"
                ),
                assumptions=["No approved revenue metric is defined in the catalog."],
            )

        for term, clarification in _AMBIGUOUS_TERMS:
            if term in q_lower:
                return QueryDraft(
                    needs_clarification=True,
                    clarification_question=clarification,
                    assumptions=[f"Term '{term}' is ambiguous without an approved metric."],
                )

        # Safe fallback query against first permitted table in catalog
        if not catalog.tables:
            return QueryDraft(
                needs_clarification=True,
                clarification_question="No tables are available under your current permissions.",
            )

        # Handle quoted search phrase safely as bound parameter
        phrase_match = re.search(r"['\"]([^'\"]+)['\"]", normalized_question)
        first_tbl = catalog.tables[0]
        cols = [c.name for c in first_tbl.columns[:4]]
        col_sql = ", ".join(cols)

        if phrase_match:
            text_cols = [
                c.name for c in first_tbl.columns if "char" in c.data_type or "text" in c.data_type
            ]
            filter_col = text_cols[0] if text_cols else cols[0]
            return QueryDraft(
                sql_template=(
                    f"SELECT {col_sql} FROM {first_tbl.qualified_name} "
                    f"WHERE {filter_col} = :search_term"
                ),
                parameters={"search_term": phrase_match.group(1)},
                assumptions=[
                    f"Filtered {first_tbl.qualified_name}.{filter_col} using exact parameter match."
                ],
            )

        return QueryDraft(
            sql_template=f"SELECT {col_sql} FROM {first_tbl.qualified_name}",
            parameters={},
            assumptions=[f"Listed top columns from {first_tbl.qualified_name}."],
        )


class OpenAIProvider:
    """OpenAI Chat Completions JSON-mode adapter."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.0) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature

    @property
    def model_name(self) -> str:
        return self._model

    def generate_draft(
        self,
        catalog: SchemaCatalogSnapshot,
        normalized_question: str,
        repair_feedback: str | None = None,
    ) -> QueryDraft:
        user_prompt = build_user_prompt(catalog, normalized_question, repair_feedback)
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self._model,
                        "temperature": self._temperature,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                return parse_query_draft_json(content)
        except httpx.HTTPError as exc:
            raise LLMGenerationError(f"OpenAI request failed: {type(exc).__name__}") from exc


class AnthropicProvider:
    """Anthropic Messages API adapter."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.0) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature

    @property
    def model_name(self) -> str:
        return self._model

    def generate_draft(
        self,
        catalog: SchemaCatalogSnapshot,
        normalized_question: str,
        repair_feedback: str | None = None,
    ) -> QueryDraft:
        user_prompt = build_user_prompt(catalog, normalized_question, repair_feedback)
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self._api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": self._model,
                        "max_tokens": 1024,
                        "temperature": self._temperature,
                        "system": SYSTEM_PROMPT,
                        "messages": [{"role": "user", "content": user_prompt}],
                    },
                )
                resp.raise_for_status()
                content = resp.json()["content"][0]["text"]
                return parse_query_draft_json(content)
        except httpx.HTTPError as exc:
            raise LLMGenerationError(f"Anthropic request failed: {type(exc).__name__}") from exc


class GeminiProvider:
    """Google Gemini GenerateContent JSON-mode adapter."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.0) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature

    @property
    def model_name(self) -> str:
        return self._model

    def generate_draft(
        self,
        catalog: SchemaCatalogSnapshot,
        normalized_question: str,
        repair_feedback: str | None = None,
    ) -> QueryDraft:
        user_prompt = build_user_prompt(catalog, normalized_question, repair_feedback)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent"
        )
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": self._api_key},
                    json={
                        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {
                            "temperature": self._temperature,
                            "responseMimeType": "application/json",
                        },
                    },
                )
                resp.raise_for_status()
                content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                return parse_query_draft_json(content)
        except httpx.HTTPError as exc:
            raise LLMGenerationError(f"Gemini request failed: {type(exc).__name__}") from exc


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Construct the configured vendor-neutral LLM provider."""
    api_key = settings.llm_api_key.get_secret_value()
    if settings.llm_provider == "mock":
        return MockLLMProvider(model_name=settings.llm_model)
    if settings.llm_provider == "openai":
        return OpenAIProvider(api_key=api_key, model=settings.llm_model, temperature=settings.llm_temperature)
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(api_key=api_key, model=settings.llm_model, temperature=settings.llm_temperature)
    if settings.llm_provider == "gemini":
        return GeminiProvider(api_key=api_key, model=settings.llm_model, temperature=settings.llm_temperature)
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
