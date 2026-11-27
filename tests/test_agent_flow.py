"""Интеграционные автотесты оркестратора агента (с детерминированным Mock LLM)."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from fin_agent.bootstrap import build_runtime
from fin_agent.config import Settings
from fin_agent.llm.openai_client import LLMClientError
from fin_agent.schemas import LLMResponse, LLMToolCall, TokenUsage


class SequenceMockLLM:
    """Мок LLM, возвращающий заданную последовательность ответов или исключений."""

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        idx = self.calls
        self.calls += 1
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        return item


def _test_settings(tmp_path: Path, max_steps: int = 6) -> Settings:
    return Settings(
        embedding_provider="lexical",
        data_dir=Path("data"),
        docs_dir=Path("docs"),
        reporting_date=date(2026, 7, 31),
        agent_max_steps=max_steps,
        trace_log_path=tmp_path / "traces.jsonl",
    )


def test_agent_calculation_assembles_deterministic_sources_and_calcs(tmp_path: Path) -> None:
    mock_llm = SequenceMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="call_1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Ромашка"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=30, total_tokens=230),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "ООО Ромашка должно компании 2 600 080,15 рублей.",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=350, completion_tokens=50, total_tokens=400),
            ),
        ]
    )

    runtime = build_runtime(_test_settings(tmp_path), llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Сколько дебиторской задолженности у контрагента «Ромашка»?")

    assert resp.status == "ok"
    assert resp.calculations
    assert resp.calculations[0].result == Decimal("2600080.15")
    assert resp.model_dump(mode="json")["calculations"][0]["result"] == 2600080.15
    assert resp.sources
    assert resp.sources[0].type == "data"
    assert set(resp.sources[0].record_ids) == {"СБ-00026", "СБ-00010"}
    assert (tmp_path / "traces.jsonl").exists()


def test_agent_honest_refusal_when_no_data(tmp_path: Path) -> None:
    mock_llm = SequenceMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="call_1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "ООО Космос"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Контрагент «ООО Космос» отсутствует в учётных данных 1С.",
                        "status": "no_data",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=250, completion_tokens=40, total_tokens=290),
            ),
        ]
    )

    runtime = build_runtime(_test_settings(tmp_path), llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Сколько должно ООО Космос?")

    assert resp.status == "no_data"
    assert resp.calculations == []
    assert resp.sources == []


def test_agent_rag_includes_verified_quote_and_drops_fabricated(tmp_path: Path) -> None:
    mock_llm = SequenceMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="call_1",
                        name="search_regulations",
                        arguments=json.dumps(
                            {"query": "просрочка дебиторки 45 дней"}, ensure_ascii=False
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=180, completion_tokens=25, total_tokens=205),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": (
                            "При просрочке 45 дней применяется Стадия 3 регламента и "
                            "формируется резерв 50%."
                        ),
                        "status": "ok",
                        "document_quotes": [
                            {
                                "file": "docs/reglament_debitor.md",
                                "quote": (
                                    "При просрочке от 45 дней задолженность включается "
                                    "в расчёт резерва по сомнительным долгам"
                                ),
                            },
                            {
                                "file": "docs/reglament_debitor.md",
                                "quote": "Выдуманная цитата, которой нет в документе",
                            },
                        ],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=400, completion_tokens=80, total_tokens=480),
            ),
        ]
    )

    runtime = build_runtime(_test_settings(tmp_path), llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Что делать при просрочке дебиторки 45 дней?")

    assert resp.status == "ok"
    doc_sources = [s for s in resp.sources if s.type == "document"]
    assert len(doc_sources) == 1
    assert doc_sources[0].file == "docs/reglament_debitor.md"
    assert "Стадия 3" in doc_sources[0].section
    assert "от 45 дней" in doc_sources[0].quote
    assert any("неверифицированная цитата" in w for w in resp.warnings)


def test_agent_handles_llm_error_gracefully(tmp_path: Path) -> None:
    mock_llm = SequenceMockLLM([LLMClientError("Timeout 30s")])
    runtime = build_runtime(_test_settings(tmp_path), llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Сколько должна Ромашка?")

    assert resp.status == "error"
    assert resp.calculations == []
    assert any("Timeout 30s" in w for w in resp.warnings)


def test_agent_enforces_max_steps_limit(tmp_path: Path) -> None:
    loop_call = LLMResponse(
        tool_calls=[
            LLMToolCall(
                id="call_loop",
                name="get_account_balances",
                arguments="{}",
            )
        ],
        usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
    )
    mock_llm = SequenceMockLLM([loop_call, loop_call])
    runtime = build_runtime(_test_settings(tmp_path, max_steps=2), llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Бесконечный цикл")

    assert resp.status == "error"
    assert any("max_steps=2" in w for w in resp.warnings)
