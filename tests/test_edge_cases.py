"""Тесты граничных случаев: даты, неоднозначные контрагенты, оплаченные счета, лимиты и треды."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from fin_agent.agent.orchestrator import estimate_input_tokens
from fin_agent.agent.prompts import build_system_prompt
from fin_agent.api.app import create_app
from fin_agent.bootstrap import build_runtime
from fin_agent.config import Settings
from fin_agent.data_layer.loader import load_csvs_into_sqlite
from fin_agent.data_layer.repository import SqliteFinanceRepository
from fin_agent.logging_setup import TraceWriter
from fin_agent.mcp_server.client import MCPStdioClient
from fin_agent.schemas import LLMResponse, LLMToolCall, RequestTrace, TokenUsage
from fin_agent.tools.payment_draft import PaymentDraftDocument, PaymentDraftStore

DATA_DIR = Path("data")
DOCS_DIR = Path("docs")
REPORTING_DATE = date(2026, 7, 31)


class _ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


def test_query_payables_paid_sums_paid_not_zero_remaining() -> None:
    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    repo = SqliteFinanceRepository(conn, REPORTING_DATE)

    res = repo.query_payables(status="paid")
    assert res["found"] is True
    assert res["amount_field"] == "paid"
    assert res["count"] == 9
    assert res["total"] == Decimal("14787622.76")
    assert res["total"] > Decimal("0.00")

    grouped = repo.query_payables(status="paid", group_by="counterparty")
    assert grouped["grouped"]
    assert grouped["total"] == Decimal("14787622.76")


def test_ambiguous_counterparty_stroy_never_merges_entities(tmp_path: Path) -> None:
    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    repo = SqliteFinanceRepository(conn, REPORTING_DATE)

    for res in (
        repo.query_receivables(counterparty="Строй"),
        repo.query_payables(counterparty="Строй"),
        repo.query_turnovers(flow="62_dt_issued", counterparty="Строй"),
    ):
        assert res["found"] is False
        assert res["ambiguous"] is True
        names = {c["name"] for c in res["candidates"]}
        assert names == {"АО СтройИнвест", "ООО СтройМастер", "ООО Гарант-Строй"}

    llm = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_receivables",
                        arguments=json.dumps({"counterparty": "Строй"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225),
            ),
            LLMResponse(
                content=json.dumps({"status": "partial", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=250, completion_tokens=15, total_tokens=265),
            ),
        ]
    )
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    rt = build_runtime(cfg, llm_client=llm)
    app = create_app(orchestrator=rt.orchestrator, settings=cfg)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Сколько должен Строй?"})
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "partial"
    assert body["calculations"] == []
    assert "2 678 147,57" not in body["answer"]
    for name in ("АО СтройИнвест", "ООО СтройМастер", "ООО Гарант-Строй"):
        assert name in body["answer"]


def test_overdue_registry_does_not_truncate_at_50_and_aligns_30_day_stage() -> None:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE counterparties (
            name TEXT PRIMARY KEY, inn TEXT, type TEXT, region TEXT, manager TEXT
        );
        CREATE TABLE receivables (
            invoice TEXT PRIMARY KEY, counterparty TEXT, contract TEXT,
            amount_text TEXT, amount_num REAL, invoice_date TEXT,
            overdue_days INTEGER, status TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO counterparties VALUES ('ООО Тест', '7700000001', 'buyer', 'Москва', 'Иванова')"
    )
    # 65 просроченных счетов, включая граничный 30-дневный
    for i in range(1, 66):
        days = 30 if i == 1 else 40
        conn.execute(
            "INSERT INTO receivables VALUES (?, 'ООО Тест', 'Д-1', '1000.00', 1000.0, "
            "'2026-06-01', ?, 'overdue')",
            (f"СБ-{i:05d}", days),
        )
    conn.commit()
    conn.execute("PRAGMA query_only = ON;")

    repo = SqliteFinanceRepository(conn, REPORTING_DATE)
    reg = repo.get_overdue_registry(min_overdue_days=1)

    assert reg["count"] == 65
    assert len(reg["items"]) == 65
    assert reg["total_overdue"] == Decimal("65000.00")
    assert sum(reg["by_stage"].values(), Decimal("0.00")) == reg["total_overdue"]

    day30_item = next(it for it in reg["items"] if it["invoice"] == "СБ-00001")
    assert "Стадия 3" in day30_item["stage"]
    assert day30_item["estimated_penalty_rub"] == Decimal("30.00")


def test_missing_account_70_does_not_call_it_counterparty(tmp_path: Path) -> None:
    llm = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="get_account_balances",
                        arguments=json.dumps({"account": "70"}),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            ),
            LLMResponse(
                content=json.dumps({"status": "no_data", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=200, completion_tokens=12, total_tokens=212),
            ),
        ]
    )
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    rt = build_runtime(cfg, llm_client=llm)
    resp = rt.orchestrator.ask("Какое сальдо по счёту 70?")

    assert resp.status == "no_data"
    assert "не найден контрагент" not in resp.answer
    assert "счёт 70" in resp.answer


def test_prompt_omits_wasted_answer_field_and_cyrillic_token_estimate() -> None:
    prompt = build_system_prompt(REPORTING_DATE)
    assert '"answer"' not in prompt

    cyr_text = "Дебиторская задолженность контрагента Ромашка на отчётную дату " * 10
    msgs = [{"role": "user", "content": cyr_text}]
    est = estimate_input_tokens(msgs)
    naive_div4 = len(json.dumps({"messages": msgs}, ensure_ascii=False)) // 4
    assert est > naive_div4


def test_trace_writer_is_thread_safe(tmp_path: Path) -> None:
    path = tmp_path / "traces.jsonl"
    writer = TraceWriter(path)
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            for j in range(10):
                writer.record(
                    RequestTrace(
                        trace_id=f"t-{idx}-{j}",
                        question=f"Вопрос {idx}-{j}",
                        status="ok",
                        steps=1,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 80
    parsed = [json.loads(line) for line in lines]
    assert len({p["trace_id"] for p in parsed}) == 80


def test_mcp_client_strips_sensitive_env_vars(monkeypatch: Any) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("MY_CUSTOM_TOKEN", "tok-123")
    monkeypatch.setenv("SAFE_APP_FLAG", "yes")

    client = MCPStdioClient()
    env = client._safe_env()

    assert "LLM_API_KEY" not in env
    assert "MY_CUSTOM_TOKEN" not in env
    assert env.get("SAFE_APP_FLAG") == "yes"


def test_payment_draft_store_evicts_oldest_when_full() -> None:
    store = PaymentDraftStore(max_entries=2)

    def _doc(idx: int) -> PaymentDraftDocument:
        return PaymentDraftDocument(
            draft_id=f"PAY-DRAFT-{idx}",
            draft_uri=f"draft://payment/PAY-DRAFT-{idx}",
            review_endpoint=f"/drafts/PAY-DRAFT-{idx}",
            recipient_name="ООО СветТех",
            recipient_inn="7719876543",
            invoice_number="ВХ-00005",
            invoice_date="2026-06-21",
            due_date="2026-08-05",
            invoice_amount=Decimal("100.00"),
            already_paid=Decimal("0.00"),
            remaining_before_payment=Decimal("100.00"),
            payment_amount=Decimal("100.00"),
            remaining_after_payment=Decimal("0.00"),
            payment_date="2026-07-31",
            purpose="Оплата по счёту ВХ-00005 от 2026-06-21",
            cash_51_balance_before=Decimal("1000.00"),
        )

    store.save(_doc(1))
    store.save(_doc(2))
    store.save(_doc(3))

    assert store.list_ids() == ["PAY-DRAFT-2", "PAY-DRAFT-3"]
    assert store.get("PAY-DRAFT-1") is None


def test_finance_tools_and_repo_reject_non_iso_dates_and_extra_fields(tmp_path: Path) -> None:
    import pytest

    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    repo = SqliteFinanceRepository(conn, REPORTING_DATE)

    # Прямой вызов репозитория с русским форматом даты не имеет права молча вернуть всю таблицу
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        repo.query_turnovers(flow="62_dt_issued", date_from="01.04.2026", date_to="30.06.2026")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        repo.query_payables(due_from="01.08.2026", due_to="31.08.2026")
    with pytest.raises(ValueError, match="диапазон"):
        repo.query_turnovers(flow="62_dt_issued", date_from="2026-06-30", date_to="2026-04-01")

    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    rt = build_runtime(cfg, llm_client=_ScriptedLLM([]))

    # Через ToolRegistry: не-ISO дата и лишние поля отклоняются на валидации Pydantic
    res_bad_date, _ = rt.tool_registry.dispatch(
        "query_turnovers",
        json.dumps({"flow": "62_dt_issued", "date_from": "01.04.2026"}),
    )
    assert res_bad_date.ok is False

    res_bad_due, _ = rt.tool_registry.dispatch(
        "query_payables",
        json.dumps({"due_from": "01.08.2026", "due_to": "31.08.2026"}),
    )
    assert res_bad_due.ok is False

    res_extra, _ = rt.tool_registry.dispatch(
        "query_receivables",
        json.dumps({"counterparty": "Ромашка", "sql_inject": "DROP TABLE receivables"}),
    )
    assert res_extra.ok is False


def test_rag_tool_respects_configured_default_top_k(tmp_path: Path) -> None:
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        rag_top_k=5,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    rt = build_runtime(cfg, llm_client=_ScriptedLLM([]))
    res, _ = rt.tool_registry.dispatch(
        "search_regulations",
        json.dumps({"query": "просрочка дебиторки резерв"}, ensure_ascii=False),
    )
    assert res.ok is True
    assert len(res.payload["chunks"]) == 5


def test_assembler_honors_llm_partial_status_on_incomplete_coverage_and_clean_paid_text(
    tmp_path: Path,
) -> None:
    # 1. Модель вернула partial (данных за отдельный месяц в ОСВ нет) -> не затираем на ok!
    llm_partial = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="get_account_balances",
                        arguments=json.dumps({"account": "68.02"}),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            ),
            LLMResponse(
                content=json.dumps({"status": "partial", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=200, completion_tokens=15, total_tokens=215),
            ),
        ]
    )
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    rt = build_runtime(cfg, llm_client=llm_partial)
    resp = rt.orchestrator.ask("Какой НДС к уплате отдельно за июль 2026?")
    assert resp.status == "partial"
    assert any("отсутствует" in w.casefold() for w in resp.warnings)
    assert "смежные данные" in resp.answer.casefold()

    # 2. Чистый текст для оплаченных счетов поставщикам (без «поставщикам (поставщиками)»)
    llm_paid = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="query_payables",
                        arguments=json.dumps({"status": "paid"}),
                    )
                ],
                usage=TokenUsage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
            ),
            LLMResponse(
                content=json.dumps({"status": "ok", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=200, completion_tokens=15, total_tokens=215),
            ),
        ]
    )
    rt_paid = build_runtime(cfg, llm_client=llm_paid)
    resp_paid = rt_paid.orchestrator.ask("Сколько оплатили поставщикам?")
    assert resp_paid.status == "ok"
    assert "(поставщиками)" not in resp_paid.answer
    assert "Оплаченные счета поставщикам на 2026-07-31" in resp_paid.answer
    assert "14 787 622,76" in resp_paid.answer
