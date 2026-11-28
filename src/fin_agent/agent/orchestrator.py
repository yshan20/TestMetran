"""Оркестратор финансового агента: контролируемый ToolLoop с лимитами и трейсингом."""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from typing import Any

from pydantic import ValidationError

from fin_agent.agent.assembler import ResponseAssembler
from fin_agent.agent.prompts import build_system_prompt
from fin_agent.config import Settings
from fin_agent.interfaces import DocumentChunk, LLMClientProtocol, ToolExecutionResult
from fin_agent.llm.openai_client import LLMClientError
from fin_agent.logging_setup import TraceWriter
from fin_agent.schemas import AskRequest, AskResponse, RequestTrace, TokenUsage, ToolCallTrace
from fin_agent.tools.base import ToolRegistry, serialize_tool_payload

logger = logging.getLogger(__name__)


def estimate_input_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Консервативная оценка входных токенов до вызова LLM (учитывает кириллицу ~2 симв./токен)."""
    payload: dict[str, Any] = {"messages": messages}
    if tools:
        payload["tools"] = tools
    raw = json.dumps(payload, ensure_ascii=False)
    cyrillic_chars = sum(1 for ch in raw if "\u0400" <= ch <= "\u04ff")
    other_chars = len(raw) - cyrillic_chars
    return max(1, math.ceil(cyrillic_chars / 2.0 + other_chars / 4.0))


def _compact_payload_for_llm(payload: dict[str, Any]) -> dict[str, Any]:
    """Убирает дублирующие детальные строки из tool-сообщения для экономии бюджета токенов."""
    compact = dict(payload)
    compact.pop("reserve_summary", None)
    if compact.get("grouped") and "records" in compact:
        compact["records"] = compact["records"][:5]
    elif isinstance(compact.get("records"), list) and len(compact["records"]) > 15:
        compact["records"] = compact["records"][:15]
    return compact


def _canonical_tool_key(name: str, raw_arguments: str) -> tuple[str, str]:
    try:
        parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
        return name, json.dumps(parsed, ensure_ascii=False, sort_keys=True)
    except json.JSONDecodeError:
        return name, raw_arguments.strip()


class FinanceAgentOrchestrator:
    """Выполняет цикл `LLM -> tool_calls -> LLM` с жёсткими лимитами витков и токенов."""

    MIN_GENERATION_TOKENS = 64

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClientProtocol,
        tool_registry: ToolRegistry,
        trace_writer: TraceWriter | None = None,
        assembler: ResponseAssembler | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm_client
        self._tools = tool_registry
        self._trace_writer = trace_writer or TraceWriter(settings.trace_log_path)
        self._assembler = assembler or ResponseAssembler()
        self._system_prompt = build_system_prompt(settings.reporting_date)

    def ask(self, raw_question: str) -> AskResponse:
        response, _trace = self.ask_with_trace(raw_question)
        return response

    def ask_with_trace(self, raw_question: str) -> tuple[AskResponse, RequestTrace]:
        trace_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()

        # 1. Входная валидация (дублируем проверку и для CLI, и для прямых вызовов сервиса)
        if len(raw_question.strip()) > self._settings.max_question_length:
            return self._finalize_error(
                trace_id=trace_id,
                question=raw_question[:100],
                started=started,
                steps=0,
                tool_traces=[],
                usage=TokenUsage(),
                answer=(
                    f"Вопрос слишком длинный (максимум {self._settings.max_question_length} симв.)."
                ),
                warning="Превышен лимит длины вопроса.",
            )
        try:
            req = AskRequest(question=raw_question)
        except ValidationError as exc:
            return self._finalize_error(
                trace_id=trace_id,
                question=raw_question[:100],
                started=started,
                steps=0,
                tool_traces=[],
                usage=TokenUsage(),
                answer="Некорректный входной вопрос: строка пуста или слишком короткая.",
                warning=str(exc.errors()[0].get("msg", exc)),
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": req.question},
        ]
        tool_schemas = self._tools.openai_schemas()
        budget_limit = self._settings.agent_max_total_tokens

        total_usage = TokenUsage()
        tool_traces: list[ToolCallTrace] = []
        tool_results: list[ToolExecutionResult] = []
        retrieved_chunks: list[DocumentChunk] = []
        seen_tool_calls: set[tuple[str, str]] = set()
        steps = 0

        for step in range(1, self._settings.agent_max_steps + 1):
            steps = step

            # 2. Учёт остатка бюджета ДО вызова LLM и расчёт предела генерации max_tokens
            remaining_budget = budget_limit - total_usage.total_tokens
            active_tools: list[dict[str, Any]] | None = tool_schemas
            est_prompt_tokens = estimate_input_tokens(messages, active_tools)
            available_for_generation = remaining_budget - est_prompt_tokens

            # Если бюджет впритык, но результаты инструментов уже есть —
            # пробуем финальный синтез без передачи схем инструментов (tools=None)
            if (
                available_for_generation < self.MIN_GENERATION_TOKENS
                and any(r.ok for r in tool_results)
            ):
                est_no_tools = estimate_input_tokens(messages, None)
                avail_no_tools = remaining_budget - est_no_tools
                if avail_no_tools >= self.MIN_GENERATION_TOKENS:
                    active_tools = None
                    est_prompt_tokens = est_no_tools
                    available_for_generation = avail_no_tools

            if remaining_budget <= 0 or available_for_generation < self.MIN_GENERATION_TOKENS:
                return self._finalize_error(
                    trace_id=trace_id,
                    question=req.question,
                    started=started,
                    steps=steps,
                    tool_traces=tool_traces,
                    usage=total_usage,
                    answer=(
                        "Недостаточно оставшегося бюджета токенов для безопасного вызова модели."
                    ),
                    warning=(
                        f"Остаток бюджета токенов ({remaining_budget}) недостаточен для вызова "
                        f"(оценка входа ~{est_prompt_tokens} токенов, лимит {budget_limit})."
                    ),
                )

            max_completion_tokens = min(available_for_generation, 2048)

            try:
                llm_resp = self._llm.chat(
                    messages=messages,
                    tools=active_tools,
                    max_tokens=max_completion_tokens,
                )
            except (LLMClientError, Exception) as exc:  # noqa: BLE001
                logger.error("trace_id=%s сбой LLM на шаге %d: %s", trace_id, step, exc)
                return self._finalize_error(
                    trace_id=trace_id,
                    question=req.question,
                    started=started,
                    steps=steps,
                    tool_traces=tool_traces,
                    usage=total_usage,
                    answer=(
                        "Не удалось получить ответ от языковой модели из-за ошибки внешнего API. "
                        "Повторите запрос позже."
                    ),
                    warning=str(exc),
                )

            total_usage.add(llm_resp.usage)

            # 3. Контроль фактического превышения бюджета ПОСЛЕ вызова (включая финальный виток)
            if total_usage.total_tokens > budget_limit:
                return self._finalize_error(
                    trace_id=trace_id,
                    question=req.question,
                    started=started,
                    steps=steps,
                    tool_traces=tool_traces,
                    usage=total_usage,
                    answer="Превышен фактический лимит бюджета токенов на обработку вопроса.",
                    warning=(
                        f"Фактический расход токенов ({total_usage.total_tokens}) "
                        f"превысил лимит ({budget_limit})."
                    ),
                )

            # Если LLM закончила вызывать инструменты -> собираем и верифицируем ответ
            if not llm_resp.tool_calls:
                response = self._assembler.assemble(
                    raw_llm_text=llm_resp.content or "",
                    tool_results=tool_results,
                    retrieved_chunks=retrieved_chunks,
                )
                trace = self._record_trace(
                    trace_id=trace_id,
                    question=req.question,
                    status=response.status,
                    steps=steps,
                    tool_traces=tool_traces,
                    usage=total_usage,
                    started=started,
                )
                return response, trace

            # Добавляем сообщение ассистента с запрошенными tool_calls
            messages.append(
                {
                    "role": "assistant",
                    "content": llm_resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in llm_resp.tool_calls
                    ],
                }
            )

            # Выполняем каждый запрошенный инструмент (с защитой от точных повторов)
            for tc in llm_resp.tool_calls:
                call_key = _canonical_tool_key(tc.name, tc.arguments)
                if call_key in seen_tool_calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": serialize_tool_payload(
                                {
                                    "note": (
                                        "Идентичный вызов уже выполнен ранее; используйте "
                                        "полученные результаты и верните финальный JSON."
                                    )
                                }
                            ),
                        }
                    )
                    continue

                seen_tool_calls.add(call_key)
                result, tc_trace = self._tools.dispatch(tc.name, tc.arguments)
                tool_traces.append(tc_trace)
                tool_results.append(result)

                # Сохраняем найденные чанки регламентов для последующей верификации цитат
                if tc.name == "search_regulations" and result.ok:
                    for ch in result.payload.get("chunks", []):
                        retrieved_chunks.append(
                            DocumentChunk(
                                chunk_id=ch["chunk_id"],
                                file=ch["file"],
                                doc_title="",
                                section=ch["section"],
                                text=ch["text"],
                            )
                        )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": serialize_tool_payload(_compact_payload_for_llm(result.payload)),
                    }
                )

        # Превышен лимит витков
        return self._finalize_error(
            trace_id=trace_id,
            question=req.question,
            started=started,
            steps=steps,
            tool_traces=tool_traces,
            usage=total_usage,
            answer=(
                "Не удалось завершить расчёт в пределах допустимого числа шагов агента. "
                "Попробуйте сформулировать вопрос конкретнее."
            ),
            warning=f"Достигнут лимит шагов агента (max_steps={self._settings.agent_max_steps}).",
        )

    def record_rejected_request(self, question: str, warnings: list[str]) -> RequestTrace:
        """Записывает трейс запроса, отклонённого валидацией до вызова LLM (steps=0, tokens=0)."""
        trace_id = uuid.uuid4().hex[:12]
        error_msg = "; ".join(w for w in warnings if w) or "Некорректный входной запрос."
        return self._record_trace(
            trace_id=trace_id,
            question=question[:200],
            status="error",
            steps=0,
            tool_traces=[],
            usage=TokenUsage(),
            started=time.perf_counter(),
            error=error_msg,
        )

    def _record_trace(
        self,
        trace_id: str,
        question: str,
        status: Any,
        steps: int,
        tool_traces: list[ToolCallTrace],
        usage: TokenUsage,
        started: float,
        error: str | None = None,
    ) -> RequestTrace:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        trace = RequestTrace(
            trace_id=trace_id,
            question=question,
            status=status,
            steps=steps,
            tool_calls=tool_traces,
            usage=usage,
            estimated_cost_usd=self._settings.estimate_cost_usd(
                usage.prompt_tokens, usage.completion_tokens
            ),
            latency_ms=latency_ms,
            error=error,
        )
        self._trace_writer.record(trace)
        return trace

    def _finalize_error(
        self,
        trace_id: str,
        question: str,
        started: float,
        steps: int,
        tool_traces: list[ToolCallTrace],
        usage: TokenUsage,
        answer: str,
        warning: str,
    ) -> tuple[AskResponse, RequestTrace]:
        trace = self._record_trace(
            trace_id=trace_id,
            question=question,
            status="error",
            steps=steps,
            tool_traces=tool_traces,
            usage=usage,
            started=started,
            error=warning,
        )
        return (
            AskResponse(
                answer=answer,
                status="error",
                calculations=[],
                sources=[],
                warnings=[warning],
            ),
            trace,
        )
