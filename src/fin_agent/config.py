"""Конфигурация приложения через переменные окружения (.env)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (DeepSeek / OpenAI-совместимый API) ---
    llm_api_key: SecretStr = Field(default=SecretStr(""), description="API-ключ LLM")
    llm_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="Базовый URL OpenAI-совместимого API",
    )
    llm_model: str = Field(default="deepseek-flash", description="Имя модели")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_base_delay_seconds: float = Field(default=1.0, gt=0.0, le=30.0)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_input_price_per_1m: float = Field(default=0.30, ge=0.0)
    llm_output_price_per_1m: float = Field(default=1.20, ge=0.0)

    # --- Лимиты агента и входная валидация ---
    agent_max_steps: int = Field(default=6, ge=1, le=15)
    agent_max_total_tokens: int = Field(default=24000, ge=100, le=200000)
    max_question_length: int = Field(default=1000, ge=10, le=10000)

    # --- Автономный локальный RAG ---
    embedding_provider: Literal["fastembed", "lexical"] = Field(default="fastembed")
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    rag_top_k: int = Field(default=3, ge=1, le=20)

    # --- Данные и учёт ---
    data_dir: Path = Field(default=Path("data"))
    docs_dir: Path = Field(default=Path("docs"))
    reporting_date: date = Field(default=date(2026, 7, 31))

    # --- MCP-клиент (опциональное подключение к MCP-серверу по stdio) ---
    mcp_enabled: bool = Field(default=False)
    mcp_timeout_seconds: float = Field(default=15.0, gt=0.0, le=60.0)

    # --- Логи и трейсинг ---
    log_level: str = Field(default="INFO")
    trace_log_path: Path | None = Field(default=Path("logs/traces.jsonl"))

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        cost = (
            (prompt_tokens / 1_000_000) * self.llm_input_price_per_1m
            + (completion_tokens / 1_000_000) * self.llm_output_price_per_1m
        )
        return round(cost, 6)
