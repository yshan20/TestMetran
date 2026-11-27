"""Клиент OpenAI-совместимого API (DeepSeek) с явным таймаутом и ретраями на 429/5xx."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from fin_agent.config import Settings
from fin_agent.schemas import LLMResponse, LLMToolCall, TokenUsage

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """Ошибка обращения к LLM API после исчерпания попыток или при невосстановимом сбое."""


class OpenAICompatibleLLMClient:
    """Обёртка над OpenAI SDK для DeepSeek с контролируемыми ретраями и учётом токенов."""

    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(self, settings: Settings) -> None:
        api_key = settings.llm_api_key.get_secret_value().strip()
        if not api_key:
            raise ValueError(
                "Не задан LLM_API_KEY. Укажите ключ в .env (см. .env.example)."
            )
        self._model = settings.llm_model
        self._temperature = settings.llm_temperature
        self._max_retries = settings.llm_max_retries
        self._retry_base_delay = settings.llm_retry_base_delay_seconds

        # Отключаем скрытые ретраи SDK, чтобы управлять задержками и логированием явно
        self._client = OpenAI(
            api_key=api_key,
            base_url=settings.llm_base_url,
            timeout=httpx.Timeout(settings.llm_timeout_seconds),
            max_retries=0,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format:
            kwargs["response_format"] = response_format
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        last_error: Exception | None = None
        total_attempts = self._max_retries + 1

        for attempt in range(total_attempts):
            try:
                completion = self._client.chat.completions.create(**kwargs)
                choice = completion.choices[0]
                msg = choice.message

                tool_calls = [
                    LLMToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=tc.function.arguments or "{}",
                    )
                    for tc in (msg.tool_calls or [])
                ]
                usage = TokenUsage(
                    prompt_tokens=getattr(completion.usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(completion.usage, "completion_tokens", 0) or 0,
                    total_tokens=getattr(completion.usage, "total_tokens", 0) or 0,
                )
                return LLMResponse(
                    content=msg.content,
                    tool_calls=tool_calls,
                    usage=usage,
                    finish_reason=choice.finish_reason,
                )
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_error = exc
                if attempt + 1 < total_attempts:
                    delay = self._retry_base_delay * (2**attempt)
                    logger.warning(
                        "Временный сбой LLM (%s), повтор %d/%d через %.1f с",
                        type(exc).__name__,
                        attempt + 1,
                        self._max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                break
            except APIStatusError as exc:
                last_error = exc
                if exc.status_code in self.RETRYABLE_STATUS_CODES and attempt + 1 < total_attempts:
                    delay = self._retry_base_delay * (2**attempt)
                    logger.warning(
                        "HTTP %d от LLM API, повтор %d/%d через %.1f с",
                        exc.status_code,
                        attempt + 1,
                        self._max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise LLMClientError(
                    f"Ошибка LLM API (HTTP {exc.status_code}): {exc.message}"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise LLMClientError(f"Непредвиденная ошибка вызова LLM: {exc}") from exc

        raise LLMClientError(
            f"LLM API недоступен после {total_attempts} попыток: {last_error}"
        ) from last_error
