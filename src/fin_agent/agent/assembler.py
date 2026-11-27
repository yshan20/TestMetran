"""Детерминированный сборщик AskResponse (correct-by-construction).

Формальный инвариант безопасности:
пользовательские поля `answer`, `calculations`, `sources` и `warnings` строятся
исключительно кодом из типизированных результатов инструментов (`ToolExecutionResult`)
и подтверждённых дословных выдержек регламентов (`DocumentSource`, прошедших `QuoteVerifier`).
Произвольный свободный текст модели (`llm_payload.answer`, `llm_payload.warnings`)
никогда не передаётся в `AskResponse`.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from fin_agent.data_layer.money import round_money
from fin_agent.interfaces import DocumentChunk, ToolExecutionResult
from fin_agent.rag.verifier import QuoteVerifier
from fin_agent.schemas import (
    AskResponse,
    Calculation,
    DataSource,
    DocumentSource,
    ResponseStatus,
    Source,
)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

FLOW_LABELS = {
    "62_dt_issued": "Оборот по счёту 62 (Дт, выставлено покупателям)",
    "62_ct_payments": "Оборот по счёту 62 (Кт, поступило оплат от покупателей)",
    "60_ct_received": "Оборот по счёту 60 (Кт, получено счетов от поставщиков)",
    "60_dt_payments": "Оборот по счёту 60 (Дт, оплачено поставщикам)",
}


class LLMQuoteItem(BaseModel):
    file: str | None = None
    quote: str


class LLMFinalPayload(BaseModel):
    answer: str = ""
    status: ResponseStatus = "ok"
    document_quotes: list[LLMQuoteItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def parse_llm_final_json(raw_text: str) -> tuple[LLMFinalPayload, bool]:
    """Парсит служебный JSON-вывод LLM (используются только `status` и `document_quotes`)."""
    text = (raw_text or "").strip()
    if not text:
        return LLMFinalPayload(status="error"), False

    candidate = text
    fence_match = JSON_FENCE_RE.search(text)
    if fence_match:
        candidate = fence_match.group(1)
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start : end + 1]

    try:
        parsed: dict[str, Any] = json.loads(candidate)
        return LLMFinalPayload.model_validate(parsed), True
    except Exception:  # noqa: BLE001
        return LLMFinalPayload(status="partial"), False


def _fmt_money(value: Decimal | int | float) -> str:
    dec = round_money(Decimal(str(value)))
    return f"{dec:,.2f}".replace(",", " ").replace(".", ",")


def _render_receivables(payload: dict[str, Any]) -> str:
    rep_date = payload.get("reporting_date", "2026-07-31")
    grouped = payload.get("grouped")
    if grouped:
        items: list[str] = []
        for idx, grp in enumerate(grouped, start=1):
            label_key = next(
                (k for k in ("counterparty", "manager", "region", "status") if k in grp),
                "group",
            )
            invs = ", ".join(grp.get("record_ids", [])[:6])
            items.append(
                f"{idx}. {grp[label_key]} — {_fmt_money(grp['total'])} RUB ({invs})"
            )
        selected_total = _fmt_money(payload["total"])
        grand_total = _fmt_money(payload.get("grand_total", payload["total"]))
        total_cnt = payload.get("total_count", payload.get("count", len(grouped)))
        return (
            f"Дебиторская задолженность по группам (покупатели должны компании на {rep_date}): "
            f"{'; '.join(items)}. Итого по выбранным группам: {selected_total} RUB "
            f"(всего в отфильтрованной выборке: {grand_total} RUB, счетов: {total_cnt})."
        )

    matched_cps = payload.get("matched_counterparties") or []
    total = _fmt_money(payload["total"])
    records = payload.get("records") or []
    count = payload.get("count", len(records))
    expr = payload.get("expression", "")

    if matched_cps:
        cp_names = ", ".join(dict.fromkeys(matched_cps))
        if count == 0:
            return (
                f"Дебиторская задолженность {cp_names} перед компанией на {rep_date} "
                f"составляет 0,00 RUB (открытых счетов нет)."
            )
        detail_items: list[str] = []
        for r in records[:5]:
            st_lbl = f"просрочка {r['overdue_days']} дн." if r["status"] == "overdue" else "текущая"
            detail_items.append(f"{r['invoice']} — {_fmt_money(r['amount'])} RUB ({st_lbl})")
        details = "; ".join(detail_items)
        return (
            f"Дебиторская задолженность {cp_names} перед компанией на {rep_date} "
            f"составляет {total} RUB (расчёт: {expr}; счета: {details})."
        )

    return (
        f"Дебиторская задолженность (покупатели должны компании на {rep_date}) "
        f"составляет {total} RUB по {count} счетам (расчёт: {expr})."
    )


def _render_payables(payload: dict[str, Any]) -> str:
    rep_date = payload.get("reporting_date", "2026-07-31")
    grouped = payload.get("grouped")
    if grouped:
        items: list[str] = []
        for idx, grp in enumerate(grouped, start=1):
            label_key = next(
                (k for k in ("counterparty", "status") if k in grp),
                "group",
            )
            invs = ", ".join(grp.get("record_ids", [])[:6])
            items.append(
                f"{idx}. {grp[label_key]} — {_fmt_money(grp['total'])} RUB ({invs})"
            )
        return (
            f"Кредиторская задолженность по группам (компания должна поставщикам на {rep_date}): "
            f"{'; '.join(items)}."
        )

    matched_cps = payload.get("matched_counterparties") or []
    total = _fmt_money(payload["total"])
    records = payload.get("records") or []
    count = payload.get("count", len(records))
    expr = payload.get("expression", "")
    target = (
        f"поставщиком {', '.join(dict.fromkeys(matched_cps))}"
        if matched_cps
        else "поставщиками"
    )
    if count == 0:
        return (
            f"Кредиторская задолженность компании перед {target} на {rep_date} "
            f"составляет 0,00 RUB."
        )
    details = "; ".join(
        f"{r['number']} ({r['counterparty']}) — {_fmt_money(r['remaining'])} RUB, "
        f"срок {r['due_date']}"
        for r in records[:5]
    )
    return (
        f"Кредиторская задолженность компании перед {target} на {rep_date} "
        f"составляет {total} RUB по {count} счетам (расчёт: {expr}; {details})."
    )


def _render_turnovers(payload: dict[str, Any]) -> str:
    flow = str(payload.get("flow", ""))
    label = FLOW_LABELS.get(flow, f"Оборот ({flow})")
    pf = payload.get("period_filter") or {}
    date_from = pf.get("date_from")
    date_to = pf.get("date_to")
    if date_from or date_to:
        period_str = f" за период {date_from or '...'}..{date_to or '...'}"
    else:
        period_str = f" за период {payload.get('data_available_period', '2026-01-01..2026-07-31')}"
    return (
        f"{label}{period_str}: {_fmt_money(payload['total'])} RUB "
        f"(документов: {payload.get('count', 0)}; расчёт: {payload.get('expression', '')})."
    )


def _render_account_balances(payload: dict[str, Any]) -> str:
    period = payload.get("period", "2026-01-01..2026-07-31")
    rows: list[str] = []
    for rec in payload.get("records", []):
        rows.append(
            f"счёт {rec['account']} — сальдо нач. Дт {_fmt_money(rec['balance_start_dt'])} / "
            f"Кт {_fmt_money(rec['balance_start_ct'])} RUB, "
            f"оборот Дт {_fmt_money(rec['turnover_dt'])} / "
            f"Кт {_fmt_money(rec['turnover_ct'])} RUB, "
            f"сальдо кон. Дт {_fmt_money(rec['balance_end_dt'])} / "
            f"Кт {_fmt_money(rec['balance_end_ct'])} RUB"
        )
    return f"Оборотно-сальдовая ведомость за {period} (account_balances.csv): {'; '.join(rows)}."


def _render_counterparty(payload: dict[str, Any]) -> str:
    rows: list[str] = []
    for rec in payload.get("records", [])[:10]:
        rows.append(
            f"{rec['name']} (ИНН {rec['inn']}, тип {rec['type']}, {rec['region']}, "
            f"менеджер {rec['manager']}) — дебиторская задолженность (должен компании): "
            f"{_fmt_money(rec['receivable_total'])} RUB; "
            f"кредиторская задолженность (компания должна): {_fmt_money(rec['payable_total'])} RUB"
        )
    return f"Справочник контрагентов (counterparties.csv): {'; '.join(rows)}."


def _render_reserve(payload: dict[str, Any]) -> str:
    rep_date = payload.get("reporting_date", "2026-07-31")
    r50 = "; ".join(
        f"{i['invoice']} ({i['counterparty']}, {i['overdue_days']} дн.) "
        f"→ {_fmt_money(i['reserve'])} RUB"
        for i in payload.get("reserve_50_items", [])
    )
    r100 = "; ".join(
        f"{i['invoice']} ({i['counterparty']}, {i['overdue_days']} дн.) "
        f"→ {_fmt_money(i['reserve'])} RUB"
        for i in payload.get("reserve_100_items", [])
    )
    return (
        f"Оценочный резерв по сомнительным долгам на {rep_date}: "
        f"{_fmt_money(payload['total_reserve'])} RUB "
        f"(50% для 45–90 дн.: {r50 or 'нет'}; 100% для >90 дн.: {r100 or 'нет'}). "
        f"KPI дебиторки: доля просроченной ДЗ — {_fmt_money(payload['overdue_share_pct'])}%, "
        f"доля ДЗ >90 дн. — {_fmt_money(payload['over_90_share_pct'])}%. "
        f"{payload.get('data_limitation', '')}"
    ).strip()


def _render_data_tool_summary(res: ToolExecutionResult) -> str:
    payload = res.payload if isinstance(res.payload, dict) else {}
    if res.tool_name == "query_receivables":
        return _render_receivables(payload)
    if res.tool_name == "query_payables":
        return _render_payables(payload)
    if res.tool_name == "query_turnovers":
        return _render_turnovers(payload)
    if res.tool_name == "get_account_balances":
        return _render_account_balances(payload)
    if res.tool_name == "lookup_counterparty":
        return _render_counterparty(payload)
    if res.tool_name == "calculate_reserve_and_kpis":
        return _render_reserve(payload)
    return ""


def _render_data_sources_footer(data_sources: list[DataSource]) -> str:
    src_parts = [
        f"{src.file} [{', '.join(src.record_ids[:10])}"
        f"{', ...' if len(src.record_ids) > 10 else ''}]"
        for src in data_sources
        if src.record_ids
    ]
    return f"Источники данных: {'; '.join(src_parts)}." if src_parts else ""


def _render_rag_sources(verified_doc_sources: list[DocumentSource]) -> str:
    clauses = [
        f"({src.file}, «{src.section}»): «{src.quote}»" for src in verified_doc_sources
    ]
    return "Согласно регламенту: " + "; ".join(clauses) + "."


def _build_deterministic_no_data_answer(ok_tools: list[ToolExecutionResult]) -> str:
    messages = [
        str(r.payload.get("message"))
        for r in ok_tools
        if isinstance(r.payload, dict) and r.payload.get("message")
    ]
    if messages:
        return "Данные по запросу отсутствуют в выгрузке 1С. " + " ".join(
            dict.fromkeys(messages)
        )
    return "Данные по запросу отсутствуют в выгрузке 1С и регламентах."


class ResponseAssembler:
    """Детерминированный сборщик `AskResponse` по принципу correct-by-construction.

    Свободный текст LLM (`answer` и `warnings`) никогда не копируется в итоговый ответ:
    - финансовые утверждения строятся исключительно из типизированных `ToolExecutionResult`;
    - регламентные утверждения строятся исключительно из дословных `DocumentSource`,
      подтверждённых `QuoteVerifier`;
    - `warnings` содержат только детерминированные системные/инструментальные предупреждения.
    """

    def __init__(self, verifier: QuoteVerifier | None = None) -> None:
        self._verifier = verifier or QuoteVerifier()

    def assemble(
        self,
        raw_llm_text: str,
        tool_results: list[ToolExecutionResult],
        retrieved_chunks: list[DocumentChunk],
    ) -> AskResponse:
        llm_payload, json_valid = parse_llm_final_json(raw_llm_text)
        warnings: list[str] = []
        if not json_valid and raw_llm_text.strip():
            warnings.append(
                "Вывод модели не соответствовал служебной JSON-схеме; "
                "ответ сформирован детерминированно по данным инструментов."
            )

        failed_tools = [r for r in tool_results if not r.ok]
        ok_tools = [r for r in tool_results if r.ok]
        data_tools = [r for r in ok_tools if r.tool_name != "search_regulations" and r.has_data]
        rag_used = any(r.tool_name == "search_regulations" for r in ok_tools)

        # 1. Детерминированный сбор расчётов, табличных источников и системных предупреждений
        calculations: list[Calculation] = []
        data_ids_by_file: dict[str, list[str]] = {}

        for res in tool_results:
            warnings.extend(res.warnings)
            if not res.ok:
                if res.error:
                    warnings.append(res.error)
                continue
            calculations.extend(res.calculations)
            for src in res.sources:
                if isinstance(src, DataSource):
                    bucket = data_ids_by_file.setdefault(src.file, [])
                    for rec_id in src.record_ids:
                        if rec_id not in bucket:
                            bucket.append(rec_id)

        data_sources: list[DataSource] = [
            DataSource(file=file_name, record_ids=ids)
            for file_name, ids in data_ids_by_file.items()
            if ids
        ]

        # 2. Дословная верификация и расширение цитат до полного пункта регламента
        verified_doc_sources: list[DocumentSource] = []
        seen_quotes: set[tuple[str, str]] = set()
        for item in llm_payload.document_quotes:
            verified = self._verifier.verify(
                quote=item.quote,
                allowed_chunks=retrieved_chunks,
                preferred_file=item.file,
            )
            if verified is None:
                warnings.append(
                    "Отброшена неверифицированная цитата (не найдена дословно в регламентах)."
                )
                continue
            key = (verified.file, verified.quote)
            if key not in seen_quotes:
                seen_quotes.add(key)
                verified_doc_sources.append(verified)

        sources: list[Source] = [*data_sources, *verified_doc_sources]

        # 3. Полный сбой инструментов -> error
        if tool_results and not ok_tools:
            return AskResponse(
                answer=(
                    "Не удалось получить данные из-за ошибки выполнения инструментов. "
                    "Повторите запрос или уточните параметры."
                ),
                status="error",
                calculations=[],
                sources=[],
                warnings=list(dict.fromkeys(w for w in warnings if w)),
            )

        # 4. Ответ без вызова инструментов -> только безопасный no_data или error
        if not tool_results:
            if llm_payload.status == "no_data":
                return AskResponse(
                    answer="Данные по запросу отсутствуют в выгрузке 1С и регламентах.",
                    status="no_data",
                    calculations=[],
                    sources=[],
                    warnings=list(dict.fromkeys(w for w in warnings if w)),
                )
            warnings.append(
                "Ответ сформирован без вызова инструментов проверки данных и не подтверждён."
            )
            return AskResponse(
                answer=(
                    "Не удалось подтвердить ответ: инструменты проверки данных 1С и регламентов "
                    "не были вызваны."
                ),
                status="error",
                calculations=[],
                sources=[],
                warnings=list(dict.fromkeys(w for w in warnings if w)),
            )

        # 5. Все успешные инструменты не нашли данных -> детерминированный no_data
        if ok_tools and all(not r.has_data for r in ok_tools):
            if llm_payload.status != "no_data":
                warnings.append(
                    "Инструменты не нашли данных; статус скорректирован на no_data."
                )
            return AskResponse(
                answer=_build_deterministic_no_data_answer(ok_tools),
                status="no_data",
                calculations=[],
                sources=[],
                warnings=list(dict.fromkeys(w for w in warnings if w)),
            )

        # 6. Детерминированная сборка ответа из подтверждённых data-инструментов и RAG-выдержек
        answer_sections: list[str] = []
        seen_rendered: set[str] = set()
        for res in data_tools:
            rendered = _render_data_tool_summary(res)
            if rendered and rendered not in seen_rendered:
                seen_rendered.add(rendered)
                answer_sections.append(rendered)

        footer = _render_data_sources_footer(data_sources)
        if footer and answer_sections:
            answer_sections.append(footer)

        has_verified_data = bool(data_tools or calculations or data_sources)
        status: ResponseStatus = "ok"

        if rag_used:
            if not verified_doc_sources:
                if not has_verified_data:
                    warnings.append(
                        "Ответ по регламентам отклонён: отсутствуют подтверждённые "
                        "дословные цитаты."
                    )
                    return AskResponse(
                        answer=(
                            "Не удалось подтвердить рекомендацию дословными цитатами "
                            "из регламентов. Неподтверждённый ответ скрыт."
                        ),
                        status="error",
                        calculations=[],
                        sources=[],
                        warnings=list(dict.fromkeys(w for w in warnings if w)),
                    )
                warnings.append(
                    "Часть ответа по регламентам не подтверждена дословными цитатами и исключена."
                )
                answer_sections.append(
                    "Рекомендации по регламентам не приведены, "
                    "так как не подтверждены дословными цитатами."
                )
                status = "partial"
            else:
                answer_sections.append(_render_rag_sources(verified_doc_sources))

        if failed_tools and status == "ok":
            status = "partial"

        if not answer_sections:
            return AskResponse(
                answer="Данные по запросу отсутствуют в выгрузке 1С и регламентах.",
                status="no_data",
                calculations=[],
                sources=[],
                warnings=list(dict.fromkeys(w for w in warnings if w)),
            )

        return AskResponse(
            answer=" ".join(answer_sections),
            status=status,
            calculations=calculations,
            sources=sources,
            warnings=list(dict.fromkeys(w for w in warnings if w)),
        )
