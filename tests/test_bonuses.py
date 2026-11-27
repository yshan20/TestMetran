"""Тесты бонусных модулей: Human approval (`draft_payment`) и реальный MCP-сервер (stdio)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from fin_agent.api.app import create_app
from fin_agent.bootstrap import build_runtime
from fin_agent.config import Settings
from fin_agent.mcp_server.client import MCPStdioClient
from fin_agent.schemas import LLMResponse, LLMToolCall, TokenUsage

DATA_DIR = Path("data")
DOCS_DIR = Path("docs")
REPORTING_DATE = date(2026, 7, 31)


class ScriptedLLM:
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


def _data_csv_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted(DATA_DIR.glob("*.csv")):
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


# --- 1. Human approval (`draft_payment`, dry-run + анти-выдумывание реквизитов) ---


def test_draft_payment_server_fills_requisites_and_keeps_data_immutable(tmp_path: Path) -> None:
    before_hashes = _data_csv_hashes()

    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="draft_payment",
                        arguments=json.dumps({"invoice_number": "ВХ-00005", "dry_run": True}),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=30, total_tokens=230),
            ),
            LLMResponse(
                content=json.dumps({"answer": "ok", "status": "ok", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=25, total_tokens=325),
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
    app = create_app(orchestrator=rt.orchestrator, settings=cfg, draft_store=rt.draft_store)

    with TestClient(app) as client:
        resp = client.post(
            "/ask", json={"question": "Подготовь черновик оплаты по счёту ВХ-00005"}
        )
        assert resp.status_code == 200
        body = resp.json()

        assert body["status"] == "ok"
        assert "dry_run=true" in body["answer"]
        assert "НЕ проведён" in body["answer"]
        assert "ООО СветТех" in body["answer"]
        assert "7719876543" in body["answer"]
        assert "2 100 617,10" in body["answer"]
        assert "draft://payment/PAY-DRAFT-" in body["answer"]
        assert body["calculations"][0]["result"] == 2100617.1

        draft_ids = rt.draft_store.list_ids()
        assert len(draft_ids) == 1
        draft_resp = client.get(f"/drafts/{draft_ids[0]}")
        assert draft_resp.status_code == 200
        doc = draft_resp.json()
        assert doc["status"] == "pending_human_approval"
        assert doc["dry_run"] is True
        assert doc["executed"] is False
        assert doc["requires_human_approval"] is True
        assert doc["recipient_name"] == "ООО СветТех"
        assert doc["recipient_inn"] == "7719876543"
        assert doc["payment_amount"] == 2100617.1
        # Назначение не выдумывает неподтверждённый НДС 20%
        assert "НДС" not in doc["purpose"]
        assert "20%" not in doc["purpose"]

    # Железная проверка неизменности data/*.csv (побитовый SHA-256)
    assert _data_csv_hashes() == before_hashes


def test_draft_payment_partial_amount_and_rejects_sub_kopeck(tmp_path: Path) -> None:
    before_hashes = _data_csv_hashes()
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="draft_payment",
                        arguments=json.dumps(
                            {"invoice_number": "ВХ-00005", "amount": "100.00", "dry_run": True}
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=30, total_tokens=230),
            ),
            LLMResponse(
                content=json.dumps({"answer": "ok", "status": "ok", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=25, total_tokens=325),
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
    app = create_app(orchestrator=rt.orchestrator, settings=cfg, draft_store=rt.draft_store)

    # 1. Отклоняем суммы, не представимые как положительный платёж в копейках
    for bad_amount in ("0.001", "0.004", "10.125", "0", "0.00"):
        res_bad, _ = rt.tool_registry.dispatch(
            "draft_payment",
            json.dumps({"invoice_number": "ВХ-00005", "amount": bad_amount}),
        )
        assert res_bad.ok is False, f"Сумма {bad_amount} должна быть отклонена"
    assert rt.draft_store.list_ids() == []

    # 2. Частичный платёж 100 RUB по ВХ-00005: expression соответствует запрошенной сумме,
    #    остаток до/после вынесен отдельно, без выдуманного НДС 20%, доступен по ссылке
    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"question": "Подготовь черновик частичного платежа 100 руб по ВХ-00005"},
        )
        assert resp.status_code == 200
        body = resp.json()

        assert body["status"] == "ok"
        assert "НДС" not in body["answer"]
        calcs_by_op = {c["operation"]: c for c in body["calculations"]}
        assert calcs_by_op["payment_draft_amount"]["result"] == 100.0
        assert calcs_by_op["payment_draft_amount"]["expression"] == "100.00"
        assert calcs_by_op["invoice_remaining_before_payment"]["result"] == 2100617.1
        assert calcs_by_op["invoice_remaining_before_payment"]["expression"] == "2100617.10 - 0.00"
        assert calcs_by_op["invoice_remaining_after_payment"]["result"] == 2100517.1
        assert (
            calcs_by_op["invoice_remaining_after_payment"]["expression"] == "2100617.10 - 100.00"
        )

        draft_ids = rt.draft_store.list_ids()
        assert len(draft_ids) == 1
        doc = client.get(f"/drafts/{draft_ids[0]}").json()
        assert doc["dry_run"] is True
        assert doc["executed"] is False
        assert doc["payment_amount"] == 100.0
        assert doc["remaining_before_payment"] == 2100617.1
        assert doc["remaining_after_payment"] == 2100517.1
        assert "НДС" not in doc["purpose"]

    assert _data_csv_hashes() == before_hashes


def test_draft_payment_rejects_fabricated_requisites_dry_run_false_and_overpay(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    rt = build_runtime(cfg, llm_client=ScriptedLLM([]))

    # 1. Запрет подставлять произвольные реквизиты (recipient_inn / recipient_name)
    res_extra, _ = rt.tool_registry.dispatch(
        "draft_payment",
        json.dumps({"invoice_number": "ВХ-00005", "recipient_inn": "0000000000"}),
    )
    assert res_extra.ok is False

    # 2. Запрет dry_run=False
    res_exec, _ = rt.tool_registry.dispatch(
        "draft_payment",
        json.dumps({"invoice_number": "ВХ-00005", "dry_run": False}),
    )
    assert res_exec.ok is False

    # 3. Запрет исходящего счёта покупателя СБ-XXXXX
    res_sb, _ = rt.tool_registry.dispatch(
        "draft_payment",
        json.dumps({"invoice_number": "СБ-00026"}),
    )
    assert res_sb.ok is False

    # 4. Запрет оплаты уже оплаченного счёта (ВХ-00003 status=paid)
    res_paid, _ = rt.tool_registry.dispatch(
        "draft_payment",
        json.dumps({"invoice_number": "ВХ-00003"}),
    )
    assert res_paid.ok is False

    # 5. Запрет переплаты сверх остатка
    res_over, _ = rt.tool_registry.dispatch(
        "draft_payment",
        json.dumps({"invoice_number": "ВХ-00005", "amount": 9999999.99}),
    )
    assert res_over.ok is False

    # 6. Двойной контрагент ООО Вектор (ВХ-00012) -> предупреждение о взаимозачёте (СБ-00020)
    res_dual, _ = rt.tool_registry.dispatch(
        "draft_payment",
        json.dumps({"invoice_number": "ВХ-00012"}),
    )
    assert res_dual.ok and res_dual.has_data
    assert any("взаимозачёт" in w.casefold() for w in res_dual.warnings)
    assert res_dual.payload["recipient_inn"] == "6658123456"
    assert res_dual.payload["payment_amount"] == 1413500.71


# --- 2. Реальный MCP-сервер и MCP-клиент (JSON-RPC 2.0 over stdio) ---


def test_mcp_stdio_real_handshake_tools_list_and_calls() -> None:
    client = MCPStdioClient(timeout_seconds=20.0)

    # 1. initialize -> tools/list
    tools = client.list_tools()
    tool_names = {t["name"] for t in tools}
    assert {"debt_snapshot", "overdue_registry"}.issubset(tool_names)

    # 2. tools/call: debt_snapshot (вся компания) — точные record_ids и слагаемые просрочки
    snap = client.call_tool("debt_snapshot", {})
    assert snap["found"] is True
    assert snap["scope"] == "company"
    assert Decimal(str(snap["total_receivables"])) == Decimal("28064859.21")
    assert Decimal(str(snap["overdue_receivables"])) == Decimal("22910843.14")
    assert len(snap["receivable_record_ids"]) == 14
    assert len(snap["overdue_receivable_record_ids"]) == 10
    for current_inv in ("СБ-00010", "СБ-00013", "СБ-00016", "СБ-00022"):
        assert current_inv not in snap["overdue_receivable_record_ids"]
    overdue_sum_from_expr = sum(
        Decimal(part.strip()) for part in snap["overdue_receivables_expression"].split("+")
    )
    assert overdue_sum_from_expr == Decimal("22910843.14")
    assert Decimal(str(snap["total_payables"])) == Decimal("10120248.16")
    assert Decimal(str(snap["cash_51_balance"])) == Decimal("19498370.80")
    assert Decimal(str(snap["estimated_reserve"])) == Decimal("8687373.03")

    # 3. tools/call: debt_snapshot (неоднозначный запрос «Строй» -> 3 кандидата, без сумм)
    ambig = client.call_tool("debt_snapshot", {"counterparty": "Строй"})
    assert ambig["found"] is False
    assert ambig["ambiguous"] is True
    cand_names = {c["name"] for c in ambig["candidates"]}
    assert cand_names == {"АО СтройИнвест", "ООО СтройМастер", "ООО Гарант-Строй"}
    assert "receivable_total" not in ambig
    assert "payable_total" not in ambig
    assert "net_position" not in ambig

    # 4. tools/call: debt_snapshot (двойной контрагент ООО Вектор)
    vektor = client.call_tool("debt_snapshot", {"counterparty": "Вектор"})
    assert vektor["found"] is True
    assert vektor["counterparty"] == "ООО Вектор"
    assert Decimal(str(vektor["net_position"])) == Decimal("-2026537.24")

    # 5. tools/call: overdue_registry (стадии и оценочная неустойка 0.1%/день)
    reg = client.call_tool("overdue_registry", {"min_overdue_days": 1})
    assert reg["found"] is True
    assert reg["count"] == 10
    assert Decimal(str(reg["total_overdue"])) == Decimal("22910843.14")
    assert Decimal(str(reg["total_estimated_penalty"])) == Decimal("1099879.76")


def test_mcp_company_overdue_sources_and_ambiguous_stroy_via_http_ask(tmp_path: Path) -> None:
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        mcp_enabled=True,
        mcp_timeout_seconds=20.0,
        trace_log_path=tmp_path / "traces.jsonl",
    )

    # 1. Компания целиком через /ask: mcp_overdue_receivables имеет ровно 10 просроченных IDs
    llm_company = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c1", name="debt_snapshot", arguments=json.dumps({}))
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=20, total_tokens=220),
            ),
            LLMResponse(
                content=json.dumps({"answer": "ok", "status": "ok", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=20, total_tokens=320),
            ),
        ]
    )
    rt1 = build_runtime(cfg, llm_client=llm_company)
    app1 = create_app(orchestrator=rt1.orchestrator, settings=cfg, draft_store=rt1.draft_store)
    with TestClient(app1) as client:
        r1 = client.post("/ask", json={"question": "Сводный снимок задолженности компании"})
        assert r1.status_code == 200
        b1 = r1.json()
    calcs_by_op = {c["operation"]: c for c in b1["calculations"]}
    overdue_calc = calcs_by_op["mcp_overdue_receivables"]
    assert overdue_calc["result"] == 22910843.14
    assert len(overdue_calc["record_ids"]) == 10
    for current_inv in ("СБ-00010", "СБ-00013", "СБ-00016", "СБ-00022"):
        assert current_inv not in overdue_calc["record_ids"]
    expr_sum = sum(Decimal(x.strip()) for x in overdue_calc["expression"].split("+"))
    assert expr_sum == Decimal("22910843.14")

    # 2. Неоднозначный запрос «Строй» через /ask: partial, 3 кандидата, без случайных сумм
    llm_stroy = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="debt_snapshot",
                        arguments=json.dumps({"counterparty": "Строй"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=20, total_tokens=220),
            ),
            LLMResponse(
                content=json.dumps({"answer": "ok", "status": "partial", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=20, total_tokens=320),
            ),
        ]
    )
    rt2 = build_runtime(cfg, llm_client=llm_stroy)
    app2 = create_app(orchestrator=rt2.orchestrator, settings=cfg, draft_store=rt2.draft_store)
    with TestClient(app2) as client:
        r2 = client.post("/ask", json={"question": "Снимок задолженности по Строй"})
        assert r2.status_code == 200
        b2 = r2.json()
    assert b2["status"] == "partial"
    assert b2["calculations"] == []
    for name in ("АО СтройИнвест", "ООО СтройМастер", "ООО Гарант-Строй"):
        assert name in b2["answer"]
    assert "2 678 147,57" not in b2["answer"]
    assert "1 153 654,54" not in b2["answer"]


def test_agent_calls_debt_snapshot_over_real_mcp_via_http_ask(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="debt_snapshot",
                        arguments=json.dumps({"counterparty": "Вектор"}, ensure_ascii=False),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225),
            ),
            LLMResponse(
                content=json.dumps({"answer": "ok", "status": "ok", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=25, total_tokens=325),
            ),
        ]
    )
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=DATA_DIR,
        docs_dir=DOCS_DIR,
        reporting_date=REPORTING_DATE,
        mcp_enabled=True,
        mcp_timeout_seconds=20.0,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    rt = build_runtime(cfg, llm_client=llm)
    app = create_app(orchestrator=rt.orchestrator, settings=cfg, draft_store=rt.draft_store)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Снимок задолженности по ООО Вектор"})
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "ok"
    assert "MCP debt_snapshot" in body["answer"]
    assert "972 973,52" in body["answer"]
    assert "2 999 510,76" in body["answer"]
    assert "-2 026 537,24" in body["answer"]
    assert {s["file"] for s in body["sources"]} == {
        "counterparties.csv",
        "receivables.csv",
        "invoices_received.csv",
    }


def test_missing_account_70_returns_no_data_even_after_unfiltered_osv_fallback(
    tmp_path: Path,
) -> None:
    llm = ScriptedLLM(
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
                tool_calls=[
                    LLMToolCall(
                        id="c2",
                        name="get_account_balances",
                        arguments=json.dumps({}),
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=20, total_tokens=220),
            ),
            LLMResponse(
                content=json.dumps({"answer": "ok", "status": "ok", "document_quotes": []}),
                usage=TokenUsage(prompt_tokens=300, completion_tokens=20, total_tokens=320),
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
    app = create_app(orchestrator=rt.orchestrator, settings=cfg, draft_store=rt.draft_store)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Какое сальдо по счёту 70?"})
        assert resp.status_code == 200
        body = resp.json()

    assert body["status"] == "no_data"
    assert body["calculations"] == []
    assert body["sources"] == []
    assert "19 498 370,80" not in body["answer"]
