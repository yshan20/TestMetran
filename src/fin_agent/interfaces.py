"""Протоколы (интерфейсы) слоёв для слабой связанности и легкой замены реализаций в проде."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from fin_agent.schemas import Calculation, LLMResponse, Source


@dataclass(slots=True)
class DocumentChunk:
    """Структурный фрагмент регламента."""

    chunk_id: str
    file: str
    doc_title: str
    section: str
    text: str


@dataclass(slots=True)
class RetrievedChunk:
    """Найденный фрагмент с оценкой релевантности."""

    chunk: DocumentChunk
    score: float


@dataclass(slots=True)
class ToolExecutionResult:
    """Унифицированный результат выполнения инструмента.

    `payload` передаётся в LLM для формирования служебного ответа,
    а `calculations`, `sources` и привязка `subject_query` детерминированно
    обрабатываются оркестратором и `ResponseAssembler`.
    """

    tool_name: str
    ok: bool
    has_data: bool
    payload: dict[str, Any]
    calculations: list[Calculation] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    subject_query: str | None = None


class EmbedderProtocol(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class VectorStoreProtocol(Protocol):
    def index(self, chunks: list[DocumentChunk]) -> None: ...

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]: ...

    @property
    def chunks(self) -> list[DocumentChunk]: ...


class LLMClientProtocol(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class FinanceRepositoryProtocol(Protocol):
    def resolve_counterparties(self, query: str) -> list[dict[str, Any]]: ...

    def query_receivables(
        self,
        counterparty: str | None = None,
        status: str | None = None,
        min_overdue_days: int | None = None,
        max_overdue_days: int | None = None,
        manager: str | None = None,
        region: str | None = None,
        group_by: str | None = None,
        top_n: int | None = None,
        limit: int = 50,
    ) -> dict[str, Any]: ...

    def query_payables(
        self,
        counterparty: str | None = None,
        status: str | None = None,
        due_from: str | None = None,
        due_to: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        group_by: str | None = None,
        top_n: int | None = None,
        limit: int = 50,
    ) -> dict[str, Any]: ...

    def query_turnovers(
        self,
        flow: str,
        date_from: str | None = None,
        date_to: str | None = None,
        counterparty: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]: ...

    def get_account_balances(self, account: str | None = None) -> dict[str, Any]: ...

    def lookup_counterparty(
        self,
        query: str | None = None,
        cp_type: str | None = None,
        region: str | None = None,
        manager: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]: ...

    def calculate_reserve_and_kpis(self) -> dict[str, Any]: ...
