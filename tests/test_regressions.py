"""Регрессионные тесты по всем 8 дефектам повторной приёмки (включая HTTP POST /ask и CSV)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from fin_agent.agent.orchestrator import FinanceAgentOrchestrator
from fin_agent.api.app import create_app
from fin_agent.bootstrap import build_runtime
from fin_agent.config import Settings
from fin_agent.data_layer.loader import load_csvs_into_sqlite
from fin_agent.data_layer.repository import SqliteFinanceRepository
from fin_agent.schemas import LLMResponse, LLMToolCall, TokenUsage
from fin_agent.tools.base import ToolRegistry
from fin_agent.tools.finance_tools import PayablesArgs, QueryPayablesTool

DATA_DIR = Path("data")
DOCS_DIR = Path("docs")
REPORTING_DATE = date(2026, 7, 31)


class ControlledMockLLM:
    """Управляемый Mock LLM, фиксирующий переданные `max_tokens` и число вызовов."""

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.received_max_tokens: list[int | None] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        idx = self.calls
        self.calls += 1
        self.received_max_tokens.append(max_tokens)
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        return item


def _make_settings(tmp_path: Path, max_tokens_budget: int = 24000) -> Settings:
    return Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        agent_max_total_tokens=max_tokens_budget,
        trace_log_path=tmp_path / "traces.jsonl",
    )


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_mod", Path("scripts/benchmark.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


# --- Дефект 1: финансовое утверждение, сбой инструмента и no_data ---


def test_defect1_http_ask_rejects_contradictory_1_ruble_for_romashka(tmp_path: Path) -> None:
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Ромашка"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Долг составляет 1 рубль",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=30, total_tokens=330),
            ),
        ]
    )
    cfg = _make_settings(tmp_path)
    runtime = build_runtime(cfg, llm_client=mock_llm)
    app = create_app(orchestrator=runtime.orchestrator, settings=cfg)

    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"question": "Сколько дебиторской задолженности у контрагента «Ромашка»?"},
        )
        assert resp.status_code == 200
        assert "X-Trace-Id" in resp.headers
        body = resp.json()

    assert body["status"] == "ok"
    assert "1 рубль" not in body["answer"]
    assert "2 600 080,15" in body["answer"]
    assert "перед компанией" in body["answer"].casefold()
    assert body["calculations"][0]["result"] == 2600080.15
    assert body["warnings"] == []


def test_defect1_tool_failure_cannot_return_ok(tmp_path: Path) -> None:
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="nonexistent_tool",
                        arguments="{}",
                    )
                ],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Всё отлично, долг 0 рублей",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            ),
        ]
    )
    runtime = build_runtime(_make_settings(tmp_path), llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Сколько должна Ромашка?")

    assert resp.status == "error"
    assert resp.calculations == []
    assert resp.sources == []
    assert resp.warnings


def test_defect1_no_data_overrides_hallucinated_ok(tmp_path: Path) -> None:
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "ООО Мираж"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Долг ООО Мираж составляет 500 000 рублей.",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=150, completion_tokens=25, total_tokens=175),
            ),
        ]
    )
    runtime = build_runtime(_make_settings(tmp_path), llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Сколько должно ООО Мираж?")

    assert resp.status == "no_data"
    assert "500 000" not in resp.answer
    assert resp.calculations == []
    assert resp.sources == []


# --- Дефект 2: RAG без подтверждённой цитаты и положительный случай с дословной цитатой ---


def test_defect2_http_ask_rag_fabricated_quote_blocks_recommendation(tmp_path: Path) -> None:
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="search_regulations",
                        arguments=json.dumps(
                            {"query": "просрочка дебиторки 45 дней"}, ensure_ascii=False
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=25, total_tokens=175),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Долг нужно простить",
                        "status": "ok",
                        "document_quotes": [
                            {
                                "file": "docs/reglament_debitor.md",
                                "quote": "При просрочке 45 дней долг автоматически прощается.",
                            }
                        ],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=40, total_tokens=340),
            ),
        ]
    )
    cfg = _make_settings(tmp_path)
    runtime = build_runtime(cfg, llm_client=mock_llm)
    app = create_app(orchestrator=runtime.orchestrator, settings=cfg)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Что делать при просрочке дебиторки 45 дней?"})
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "error"
    assert "простить" not in body["answer"].casefold()
    assert body["sources"] == []
    assert body["warnings"]


def test_defect2_http_ask_rag_verbatim_quote_positive_case(tmp_path: Path) -> None:
    verbatim = (
        "При просрочке от 45 дней задолженность включается в расчёт резерва по сомнительным долгам"
    )
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="search_regulations",
                        arguments=json.dumps(
                            {"query": "просрочка дебиторки 45 дней"}, ensure_ascii=False
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=25, total_tokens=175),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": (
                            "При просрочке 45 дней применяются меры Стадии 3 и задолженность "
                            "включается в расчёт резерва по сомнительным долгам (50%)."
                        ),
                        "status": "ok",
                        "document_quotes": [
                            {"file": "docs/reglament_debitor.md", "quote": verbatim}
                        ],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=320, completion_tokens=55, total_tokens=375),
            ),
        ]
    )
    cfg = _make_settings(tmp_path)
    runtime = build_runtime(cfg, llm_client=mock_llm)
    app = create_app(orchestrator=runtime.orchestrator, settings=cfg)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Что делать при просрочке дебиторки 45 дней?"})
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "ok"
    assert body["warnings"] == []
    assert len(body["sources"]) == 1
    src = body["sources"][0]
    assert src["type"] == "document"
    assert src["file"] == "docs/reglament_debitor.md"
    assert "Стадия 3" in src["section"]
    assert "от 45 дней" in src["quote"]


# --- Дефект 3: разделение агрегации/фильтрации/ранжирования и лимита детализации ---


def test_defect3_turnovers_q2_full_aggregation_with_limit_3() -> None:
    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    repo = SqliteFinanceRepository(conn, REPORTING_DATE)

    # Эталон напрямую из сырого CSV
    with (DATA_DIR / "invoices_issued.csv").open(encoding="utf-8-sig") as f:
        q2_rows = [r for r in csv.DictReader(f) if "2026-04-01" <= r["date"] <= "2026-06-30"]
    expected_total = sum(Decimal(r["amount"]) for r in q2_rows)

    res = repo.query_turnovers(
        flow="62_dt_issued",
        date_from="2026-04-01",
        date_to="2026-06-30",
        limit=3,
    )
    assert res["total"] == expected_total == Decimal("21397501.10")
    assert res["count"] == len(q2_rows) == 11
    assert res["returned_count"] == 3
    assert res["truncated"] is True
    assert len(res["records"]) == 3
    assert len(res["record_ids"]) == 11


def test_defect3_receivables_and_payables_full_sample_with_small_limit() -> None:
    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    repo = SqliteFinanceRepository(conn, REPORTING_DATE)

    # Фильтр по менеджеру Козлов Д.М. должен сработать по полной выборке даже при limit=1
    kozlov = repo.query_receivables(status="overdue", manager="Козлов", limit=1)
    assert kozlov["total"] == Decimal("5132734.26")
    assert kozlov["count"] == 3
    assert kozlov["returned_count"] == 1
    assert len(kozlov["records"]) == 1
    assert len(kozlov["record_ids"]) == 3

    # Ранжирование top_n=5 не зависит от limit=2
    top5 = repo.query_receivables(status="overdue", group_by="counterparty", top_n=5, limit=2)
    assert len(top5["grouped"]) == 5
    assert top5["grouped"][0]["counterparty"] == "ООО ПродТорг"
    assert top5["grouped"][0]["total"] == Decimal("5605469.33")
    assert len(top5["records"]) == 2

    # Полная сумма кредиторки при limit=2
    payables = repo.query_payables(limit=2)
    assert payables["total"] == Decimal("10120248.16")
    assert payables["count"] == 7
    assert payables["returned_count"] == 2
    assert len(payables["records"]) == 2
    assert len(payables["record_ids"]) == 7


# --- Дефект 4: query_payables(group_by="counterparty", top_n=1) проверяемость сумм ---


def test_defect4_payables_group_by_top1_matches_sources() -> None:
    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    repo = SqliteFinanceRepository(conn, REPORTING_DATE)
    tool = QueryPayablesTool(repo)

    result = tool.execute(PayablesArgs(group_by="counterparty", top_n=1))
    assert result.ok and result.has_data
    assert len(result.calculations) == 1
    calc = result.calculations[0]
    assert calc.result == Decimal("3035248.85")
    assert set(calc.record_ids) == {"ВХ-00005", "ВХ-00016"}
    assert len(result.sources) == 1
    assert result.sources[0].file == "invoices_received.csv"
    assert set(result.sources[0].record_ids) == {"ВХ-00005", "ВХ-00016"}

    # Сверяем напрямую с сырым CSV
    with (DATA_DIR / "invoices_received.csv").open(encoding="utf-8-sig") as f:
        rows = {r["number"]: r for r in csv.DictReader(f)}
    csv_sum = sum(
        Decimal(rows[inv]["amount"]) - Decimal(rows[inv]["paid"])
        for inv in result.sources[0].record_ids
    )
    assert csv_sum == calc.result == Decimal("3035248.85")


# --- Дефект 5: отражение допущения об отсутствии обеспечения по п. 4.2 УП ---


def test_defect5_reserve_exposes_collateral_limitation_in_user_response(tmp_path: Path) -> None:
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="calculate_reserve_and_kpis",
                        arguments="{}",
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Сумма резерва на 31.07.2026 составляет 8 687 373,03 рублей.",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=40, total_tokens=340),
            ),
        ]
    )
    cfg = _make_settings(tmp_path)
    runtime = build_runtime(cfg, llm_client=mock_llm)
    app = create_app(orchestrator=runtime.orchestrator, settings=cfg)

    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"question": "Какой резерв по сомнительным долгам на 31.07.2026?"},
        )
        assert resp.status_code == 200
        body = resp.json()

    assert body["calculations"][0]["result"] == 8687373.03
    assert "оценочный" in body["calculations"][0]["description"].casefold()
    assert "4.2" in body["calculations"][0]["description"]
    assert any("4.2" in w and "обеспечени" in w.casefold() for w in body["warnings"])
    assert "обеспечени" in body["answer"].casefold()


# --- Дефект 6: бюджет токенов до вызова, max_tokens и фактическое превышение ---


def test_defect6_token_budget_1000_blocks_before_call_when_input_exceeds(tmp_path: Path) -> None:
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                content='{"answer":"ok","status":"ok"}',
                usage=TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            )
        ]
    )
    cfg = _make_settings(tmp_path, max_tokens_budget=1000)
    runtime = build_runtime(cfg, llm_client=mock_llm)
    resp = runtime.orchestrator.ask("Сколько должна Ромашка?")

    assert resp.status == "error"
    assert mock_llm.calls == 0
    assert any("бюджет" in w.casefold() for w in resp.warnings)


def test_defect6_sets_max_tokens_and_rejects_actual_usage_overflow(tmp_path: Path) -> None:
    # Компактный реестр инструментов позволяет сделать вызов в рамках бюджета 1000,
    # а модель возвращает фактический usage=1500 -> обязательный отказ (status="error")
    mock_llm = ControlledMockLLM(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Тестовый финальный ответ",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=900, completion_tokens=600, total_tokens=1500),
            )
        ]
    )
    cfg = _make_settings(tmp_path, max_tokens_budget=1000)
    orch = FinanceAgentOrchestrator(
        settings=cfg,
        llm_client=mock_llm,
        tool_registry=ToolRegistry([]),
    )
    resp = orch.ask("Короткий вопрос")

    assert mock_llm.calls == 1
    assert mock_llm.received_max_tokens[0] is not None
    assert 64 <= mock_llm.received_max_tokens[0] < 1000
    assert resp.status == "error"
    assert any("1500" in w and "1000" in w for w in resp.warnings)


# --- Дефект 7: benchmark.py не засчитывает HTTP 200 + status=error и не ставит нули без трейса ---


def test_defect7_benchmark_accounting_and_trace_correlation(tmp_path: Path) -> None:
    bench = _load_benchmark_module()
    trace_path = tmp_path / "traces.jsonl"

    # В файле есть чужой последний трейс и трейс для trace-ok-1, но НЕТ трейса для trace-missing
    trace_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "trace_id": "trace-ok-1",
                        "question": "Q1",
                        "usage": {"total_tokens": 600},
                        "estimated_cost_usd": 0.0004,
                    }
                ),
                json.dumps(
                    {
                        "trace_id": "trace-other-last",
                        "question": "OTHER",
                        "usage": {"total_tokens": 9999},
                        "estimated_cost_usd": 0.99,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    responses = iter(
        [
            # 1. HTTP 200, но прикладной статус error -> НЕ должен попасть в успешные
            httpx.Response(
                200,
                headers={"X-Trace-Id": "trace-err"},
                json={
                    "answer": "err",
                    "status": "error",
                    "calculations": [],
                    "sources": [],
                    "warnings": ["x"],
                },
            ),
            # 2. HTTP 200, status=ok, трейс существует (но НЕ последний в файле!)
            httpx.Response(
                200,
                headers={"X-Trace-Id": "trace-ok-1"},
                json={
                    "answer": "ok",
                    "status": "ok",
                    "calculations": [],
                    "sources": [],
                    "warnings": [],
                },
            ),
            # 3. HTTP 200, status=ok, трейса нет -> НЕ должен подставлять 0
            httpx.Response(
                200,
                headers={"X-Trace-Id": "trace-missing"},
                json={
                    "answer": "ok",
                    "status": "ok",
                    "calculations": [],
                    "sources": [],
                    "warnings": [],
                },
            ),
        ]
    )

    transport = httpx.MockTransport(lambda _req: next(responses))
    with httpx.Client(transport=transport) as client:
        stats = bench.run_benchmark(
            client=client,
            url="http://test/ask",
            runs=3,
            trace_path=trace_path,
            questions=[("Тест", "Q1")],
        )

    assert len(stats) == 1
    s = stats[0]
    assert s.total_runs == 3
    assert s.ok_runs == 2
    assert s.failed_runs == 1
    assert s.missing_traces == 1
    assert s.avg_tokens is None
    assert s.avg_cost_usd is None
    table = bench.format_markdown_table(stats)
    assert "2/3" in table
    assert "N/A (нет трейса)" in table

    # Проверка строгого совпадения по trace_id, а не по последней строке
    matched = bench.find_trace_by_id(trace_path, "trace-ok-1")
    assert matched is not None
    assert matched["usage"]["total_tokens"] == 600


# --- Дефект 8: защита .gitignore от локальных .env* файлов ---


def test_defect8_gitignore_covers_env_variants_and_keeps_example() -> None:
    lines = [
        line.strip()
        for line in Path(".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert ".env" in lines
    assert ".env.*" in lines
    assert "!.env.example" in lines


# --- Формальный инвариант (correct-by-construction): направление долга, ставки RAG, 2 тула ---


def test_revise1_http_ask_rejects_inverted_debt_direction_and_accepts_correct(
    tmp_path: Path,
) -> None:
    # Негативный кейс: query_receivables, модель пишет «Мы задолжали» и инжектит warnings
    bad_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Ромашка"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Мы задолжали ООО «Ромашка» 2 600 080,15 рублей.",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": ["Выдуманное предупреждение модели"],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=30, total_tokens=330),
            ),
        ]
    )
    cfg = _make_settings(tmp_path)
    runtime = build_runtime(cfg, llm_client=bad_llm)
    with TestClient(create_app(orchestrator=runtime.orchestrator, settings=cfg)) as client:
        resp = client.post("/ask", json={"question": "Сколько нам должна Ромашка?"})
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "ok"
    assert "мы задолжали" not in body["answer"].casefold()
    assert "мы должны" not in body["answer"].casefold()
    assert "перед компанией" in body["answer"].casefold()
    assert "2 600 080,15" in body["answer"]
    assert body["calculations"][0]["result"] == 2600080.15
    assert body["sources"] == [
        {"type": "data", "file": "receivables.csv", "record_ids": ["СБ-00026", "СБ-00010"]}
    ]
    assert body["warnings"] == []

    # Позитивный кейс: правильное направление долга -> status=ok, warnings=[]
    good_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Ромашка"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225),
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
                usage=TokenUsage(prompt_tokens=300, completion_tokens=30, total_tokens=330),
            ),
        ]
    )
    rt_good = build_runtime(cfg, llm_client=good_llm)
    with TestClient(create_app(orchestrator=rt_good.orchestrator, settings=cfg)) as client:
        resp_ok = client.post("/ask", json={"question": "Сколько нам должна Ромашка?"})
        assert resp_ok.status_code == 200
        ok_body = resp_ok.json()

    assert ok_body["status"] == "ok"
    assert ok_body["warnings"] == []
    assert "2 600 080,15" in ok_body["answer"]
    assert ok_body["sources"] == [
        {"type": "data", "file": "receivables.csv", "record_ids": ["СБ-00026", "СБ-00010"]}
    ]


def test_revise2_http_ask_rag_rejects_wrong_45_and_99_percent_rate_and_emits_50(
    tmp_path: Path,
) -> None:
    quote = (
        "При просрочке от 45 дней задолженность включается в расчёт "
        "резерва по сомнительным долгам"
    )
    cfg = _make_settings(tmp_path)

    # Негативные кейсы: подлинная цитата + ложная ставка «(45% суммы)» и «(99% суммы)»
    for bad_rate in ("45%", "99%"):
        bad_llm = ControlledMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="c1",
                            name="search_regulations",
                            arguments=json.dumps(
                                {"query": "просрочка дебиторки 45 дней"}, ensure_ascii=False
                            ),
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=150, completion_tokens=25, total_tokens=175),
                ),
                LLMResponse(
                    content=json.dumps(
                        {
                            "answer": (
                                "При просрочке от 45 дней задолженность включается в расчёт "
                                f"резерва по сомнительным долгам ({bad_rate} суммы)."
                            ),
                            "status": "ok",
                            "document_quotes": [
                                {"file": "docs/reglament_debitor.md", "quote": quote}
                            ],
                            "warnings": ["Произвольное предупреждение модели"],
                        },
                        ensure_ascii=False,
                    ),
                    usage=TokenUsage(prompt_tokens=300, completion_tokens=45, total_tokens=345),
                ),
            ]
        )
        rt_bad = build_runtime(cfg, llm_client=bad_llm)
        with TestClient(create_app(orchestrator=rt_bad.orchestrator, settings=cfg)) as client:
            resp = client.post(
                "/ask", json={"question": "Что делать при просрочке дебиторки 45 дней?"}
            )
            assert resp.status_code == 200
            body = resp.json()

        assert body["status"] == "ok"
        assert bad_rate not in body["answer"]
        assert "50% суммы" in body["answer"]
        assert quote in body["answer"]
        assert body["warnings"] == []
        assert body["sources"][0]["type"] == "document"


def test_revise3_two_tool_and_hybrid_and_top5_grounded_by_construction(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)

    # 1. Двухинструментный ответ (ДЗ + КЗ по двойному контрагенту ООО Вектор)
    two_tool_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Вектор"}, ensure_ascii=False),
                    ),
                    LLMToolCall(
                        id="c2",
                        name="query_payables",
                        arguments=json.dumps({"counterparty": "Вектор"}, ensure_ascii=False),
                    ),
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=40, total_tokens=240),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Мы ничего не должны Вектору.",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": ["Ложное предупреждение"],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=350, completion_tokens=40, total_tokens=390),
            ),
        ]
    )
    rt_two = build_runtime(cfg, llm_client=two_tool_llm)
    with TestClient(create_app(orchestrator=rt_two.orchestrator, settings=cfg)) as client:
        b = client.post("/ask", json={"question": "Сверка ДЗ и КЗ по ООО Вектор"}).json()

    assert b["status"] == "ok"
    assert b["warnings"] == []
    assert "972 973,52" in b["answer"]
    assert "2 999 510,76" in b["answer"]
    assert "перед компанией" in b["answer"].casefold()
    assert "компании перед поставщиком" in b["answer"].casefold()
    assert {s["file"] for s in b["sources"]} == {"receivables.csv", "invoices_received.csv"}

    # 2. Смешанный ответ (Ромашка + регламент 45 дней) с верифицированной цитатой и без цитаты
    quote = "Дело передаётся юристу для оценки перспектив взыскания."
    hybrid_ok_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Ромашка"}, ensure_ascii=False),
                    ),
                    LLMToolCall(
                        id="c2",
                        name="search_regulations",
                        arguments=json.dumps(
                            {"query": "просрочка дебиторки 45 дней"}, ensure_ascii=False
                        ),
                    ),
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=40, total_tokens=240),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Мы задолжали Ромашке 1 рубль, простите долг!",
                        "status": "ok",
                        "document_quotes": [
                            {"file": "docs/reglament_debitor.md", "quote": quote}
                        ],
                        "warnings": ["Фейк"],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=350, completion_tokens=40, total_tokens=390),
            ),
        ]
    )
    rt_hyb = build_runtime(cfg, llm_client=hybrid_ok_llm)
    with TestClient(create_app(orchestrator=rt_hyb.orchestrator, settings=cfg)) as client:
        hb = client.post("/ask", json={"question": "Долг Ромашки и меры при 45 дн."}).json()

    assert hb["status"] == "ok"
    assert hb["warnings"] == []
    assert "простите" not in hb["answer"].casefold()
    assert "2 600 080,15" in hb["answer"]
    assert quote in hb["answer"]
    assert {s["type"] for s in hb["sources"]} == {"data", "document"}

    # 3. Топ-5 должников: имена жёстко привязаны к суммам даже при перестановке у модели
    top5_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps(
                            {"status": "overdue", "group_by": "counterparty", "top_n": 5},
                            ensure_ascii=False,
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=30, total_tokens=230),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "ПродТорг 1 руб., ТоргСервис 2 руб.",
                        "status": "ok",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=350, completion_tokens=30, total_tokens=380),
            ),
        ]
    )
    rt_top5 = build_runtime(cfg, llm_client=top5_llm)
    with TestClient(create_app(orchestrator=rt_top5.orchestrator, settings=cfg)) as client:
        tb = client.post("/ask", json={"question": "Топ-5 должников по сумме просрочки"}).json()

    assert tb["status"] == "ok"
    assert "1. ООО ПродТорг — 5 605 469,33 RUB" in tb["answer"]
    assert "2. ООО ТоргСервис — 3 993 696,73 RUB" in tb["answer"]
    assert "3. ИП Смирнов А.А. — 3 121 675,86 RUB" in tb["answer"]
    assert "4. АО СтройИнвест — 2 678 147,57 RUB" in tb["answer"]
    assert "5. ООО ДорСервис — 2 186 083,22 RUB" in tb["answer"]


# --- Приёмка d5dcc80: привязка субъекта при расширении поиска и вложенный ```json``` ---


def test_revise4_unknown_subject_with_exploratory_broadening_returns_no_data(
    tmp_path: Path,
) -> None:
    # Точная последовательность из live-results.json по «Квазипульсар»
    llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Квазипульсар"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225),
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c2",
                        name="lookup_counterparty",
                        arguments=json.dumps({"query": "Квазипульсар"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=300, completion_tokens=25, total_tokens=325),
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c3",
                        name="query_receivables",
                        arguments=json.dumps({"group_by": "counterparty"}, ensure_ascii=False),
                    ),
                    LLMToolCall(
                        id="c4",
                        name="lookup_counterparty",
                        arguments="{}",
                    ),
                ],
                usage=TokenUsage(prompt_tokens=400, completion_tokens=35, total_tokens=435),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Контрагент Квазипульсар не найден.",
                        "status": "no_data",
                        "document_quotes": [],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=500, completion_tokens=30, total_tokens=530),
            ),
        ]
    )
    cfg = _make_settings(tmp_path)
    rt = build_runtime(cfg, llm_client=llm)
    with TestClient(create_app(orchestrator=rt.orchestrator, settings=cfg)) as client:
        resp = client.post(
            "/ask",
            json={"question": "Сколько дебиторской задолженности у компании Квазипульсар?"},
        )
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "no_data"
    assert body["calculations"] == []
    assert body["sources"] == []
    assert "28 064 859" not in body["answer"]
    assert "Смирнов" not in body["answer"]
    assert "Квазипульсар" in body["answer"]


def test_revise4_alternate_spelling_and_compound_two_subjects(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)

    # 1. Другая форма того же юрлица («А.А. Смирнов» -> справочник -> «ИП Смирнов А.А.») => ok
    alt_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "А.А. Смирнов"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c2", name="lookup_counterparty", arguments="{}"),
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=20, total_tokens=220),
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c3",
                        name="query_receivables",
                        arguments=json.dumps(
                            {"counterparty": "ИП Смирнов А.А."}, ensure_ascii=False
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=250, completion_tokens=20, total_tokens=270),
            ),
            LLMResponse(
                content=json.dumps(
                    {"answer": "ok", "status": "ok", "document_quotes": [], "warnings": []}
                ),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=20, total_tokens=320),
            ),
        ]
    )
    rt_alt = build_runtime(cfg, llm_client=alt_llm)
    with TestClient(create_app(orchestrator=rt_alt.orchestrator, settings=cfg)) as client:
        b_alt = client.post("/ask", json={"question": "Долг А.А. Смирнов"}).json()

    assert b_alt["status"] == "ok"
    assert b_alt["warnings"] == []
    assert "6 034 727,01" in b_alt["answer"]
    assert "Справочник контрагентов" not in b_alt["answer"]
    assert set(b_alt["sources"][0]["record_ids"]) == {"СБ-00014", "СБ-00022"}

    # 2. Две организации с общим префиксом «Торг»: ООО ТоргСервис и ООО ТоргСнаб => partial!
    prefix_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "ТоргСнаб"}, ensure_ascii=False),
                    ),
                    LLMToolCall(
                        id="c2",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "ТоргСервис"}, ensure_ascii=False),
                    ),
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=40, total_tokens=240),
            ),
            LLMResponse(
                content=json.dumps(
                    {"answer": "ok", "status": "ok", "document_quotes": [], "warnings": []}
                ),
                usage=TokenUsage(prompt_tokens=350, completion_tokens=25, total_tokens=375),
            ),
        ]
    )
    rt_pref = build_runtime(cfg, llm_client=prefix_llm)
    with TestClient(create_app(orchestrator=rt_pref.orchestrator, settings=cfg)) as client:
        b_pref = client.post(
            "/ask",
            json={"question": "Сколько должны ООО ТоргСервис и ООО ТоргСнаб по отдельности?"},
        ).json()

    assert b_pref["status"] == "partial"
    assert "3 993 696,73" in b_pref["answer"]
    assert "ТоргСнаб" in b_pref["answer"]
    assert b_pref["sources"] == [
        {"type": "data", "file": "receivables.csv", "record_ids": ["СБ-00009"]}
    ]
    assert any("ТоргСнаб" in w for w in b_pref["warnings"])

    # 3. Составной запрос (Ромашка + Квазипульсар) с обзорным lookup => partial без чужих строк
    comp_llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Ромашка"}, ensure_ascii=False),
                    ),
                    LLMToolCall(
                        id="c2",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Квазипульсар"}, ensure_ascii=False),
                    ),
                    LLMToolCall(id="c3", name="lookup_counterparty", arguments="{}"),
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=40, total_tokens=240),
            ),
            LLMResponse(
                content=json.dumps(
                    {"answer": "ok", "status": "partial", "document_quotes": [], "warnings": []}
                ),
                usage=TokenUsage(prompt_tokens=350, completion_tokens=25, total_tokens=375),
            ),
        ]
    )
    rt_comp = build_runtime(cfg, llm_client=comp_llm)
    with TestClient(create_app(orchestrator=rt_comp.orchestrator, settings=cfg)) as client:
        b_comp = client.post(
            "/ask", json={"question": "Долг ООО Ромашка и ООО Квазипульсар"}
        ).json()

    assert b_comp["status"] == "partial"
    assert "2 600 080,15" in b_comp["answer"]
    assert "Квазипульсар" in b_comp["answer"]
    assert "Справочник контрагентов" not in b_comp["answer"]
    assert b_comp["sources"] == [
        {"type": "data", "file": "receivables.csv", "record_ids": ["СБ-00026", "СБ-00010"]}
    ]
    assert any("Квазипульсар" in w for w in b_comp["warnings"])


def test_revise5_parse_llm_final_json_preserves_quotes_with_nested_fence(tmp_path: Path) -> None:
    quote = (
        "При просрочке от 45 дней задолженность включается в расчёт "
        "резерва по сомнительным долгам"
    )
    nested_answer = 'Пример оформления:\n```json\n{"fake": true}\n```\nЛожный совет.'
    llm = ControlledMockLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="search_regulations",
                        arguments=json.dumps(
                            {"query": "просрочка дебиторки 45 дней"}, ensure_ascii=False
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=25, total_tokens=175),
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": nested_answer,
                        "status": "ok",
                        "document_quotes": [
                            {"file": "docs/reglament_debitor.md", "quote": quote}
                        ],
                        "warnings": [],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=45, total_tokens=345),
            ),
        ]
    )
    cfg = _make_settings(tmp_path)
    rt = build_runtime(cfg, llm_client=llm)
    with TestClient(create_app(orchestrator=rt.orchestrator, settings=cfg)) as client:
        resp = client.post("/ask", json={"question": "Что делать при просрочке дебиторки 45 дней?"})
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "ok"
    assert body["warnings"] == []
    assert "fake" not in body["answer"]
    assert "50% суммы" in body["answer"]
    assert len(body["sources"]) == 1
    assert body["sources"][0]["type"] == "document"
    assert body["sources"][0]["file"] == "docs/reglament_debitor.md"
    assert quote in body["sources"][0]["quote"]
