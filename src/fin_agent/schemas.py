"""Строгие Pydantic-схемы запросов, ответов, источников и трейсов."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

ResponseStatus = Literal["ok", "no_data", "partial", "error"]


class AskRequest(BaseModel):
    """Входной запрос пользователя."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=2,
        max_length=10000,
        description="Вопрос по финансовым данным 1С или регламентам",
    )

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Вопрос не может быть пустым.")
        return cleaned


class Calculation(BaseModel):
    """Один проверяемый расчёт, выполненный кодом."""

    operation: str = Field(..., description="Тип операции: sum, top_n, ratio, reserve и т.д.")
    expression: str = Field(..., description="Явное выражение или формула расчёта")
    result: Decimal | int | float = Field(..., description="Результат расчёта")
    currency: str | None = Field(default="RUB", description="Валюта (если применимо)")
    unit: str | None = Field(default=None, description="Единица измерения (%, дней, шт.)")
    description: str | None = Field(default=None, description="Пояснение к расчёту")
    source_file: str | None = Field(default=None, description="Файл-источник расчёта")
    record_ids: list[str] = Field(
        default_factory=list,
        description="Идентификаторы записей, участвовавших именно в этом расчёте",
    )

    @field_serializer("result")
    def serialize_result(self, value: Decimal | int | float) -> int | float:
        if isinstance(value, Decimal):
            return float(value)
        return value


class DataSource(BaseModel):
    """Ссылка на табличные данные с устойчивыми идентификаторами записей."""

    type: Literal["data"] = "data"
    file: str
    record_ids: list[str] = Field(default_factory=list)


class DocumentSource(BaseModel):
    """Ссылка на регламент с разделом и дословной цитатой."""

    type: Literal["document"] = "document"
    file: str
    section: str
    quote: str


Source = Annotated[DataSource | DocumentSource, Field(discriminator="type")]


class AskResponse(BaseModel):
    """Обязательная JSON-схема ответа агента."""

    answer: str
    status: ResponseStatus
    calculations: list[Calculation] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# --- Внутренние модели для трейсинга и LLM ---


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


class LLMToolCall(BaseModel):
    id: str
    name: str
    arguments: str


class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str | None = None


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    duration_ms: float
    ok: bool
    error: str | None = None


class RequestTrace(BaseModel):
    trace_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    question: str
    status: ResponseStatus
    steps: int
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None
