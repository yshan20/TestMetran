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
from fin_agent.data_layer.repository import normalize_name, strip_legal_form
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
    """Парсит служебный JSON-вывод LLM (используются только `status` и `document_quotes`).

    Сначала разбирает верхнеуровневый JSON целиком, чтобы вложенные блоки ```json {} ```
    внутри строкового поля `answer` не перебивали внешний объект и не теряли `document_quotes`.
    """
    text = (raw_text or "").strip()
    if not text:
        return LLMFinalPayload(status="error"), False

    # 1. Сначала пробуем распарсить верхнеуровневый JSON напрямую
    try:
        parsed_direct: Any = json.loads(text)
        if isinstance(parsed_direct, dict):
            return LLMFinalPayload.model_validate(parsed_direct), True
    except Exception:  # noqa: BLE001
        pass

    # 2. Только если прямой JSON невалиден — ищем обёрнутый ```json ... ``` или { ... }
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


def _render_ambiguous_counterparty(payload: dict[str, Any], label: str) -> str:
    q = payload.get("counterparty_query", "")
    cands = payload.get("candidates") or []
    cand_list = "; ".join(
        f"{c['name']} (ИНН {c['inn']}, тип {c.get('type', '-')})" for c in cands
    )
    return (
        f"Запрос «{q}» неоднозначен ({label}): найдено {len(cands)} контрагента — "
        f"{cand_list}. Суммы не показаны, чтобы не смешать разные юрлица; "
        "уточните полное наименование или ИНН."
    )


def _render_receivables(payload: dict[str, Any]) -> str:
    if payload.get("ambiguous"):
        return _render_ambiguous_counterparty(payload, "дебиторская задолженность")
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
    if payload.get("ambiguous"):
        return _render_ambiguous_counterparty(payload, "кредиторская задолженность")
    rep_date = payload.get("reporting_date", "2026-07-31")
    is_paid = payload.get("amount_field") == "paid"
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
        prefix = (
            f"Оплаченные счета поставщикам по группам (на {rep_date})"
            if is_paid
            else (
                "Кредиторская задолженность по группам "
                f"(компания должна поставщикам на {rep_date})"
            )
        )
        return f"{prefix}: {'; '.join(items)}."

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
    paid_target = (
        f"поставщику {', '.join(dict.fromkeys(matched_cps))}"
        if matched_cps
        else "поставщикам"
    )
    if count == 0:
        if is_paid:
            return f"Оплаченные счета {paid_target} на {rep_date} отсутствуют (0,00 RUB)."
        return (
            f"Кредиторская задолженность компании перед {target} на {rep_date} "
            f"составляет 0,00 RUB."
        )
    if is_paid:
        details = "; ".join(
            f"{r['number']} ({r['counterparty']}) — оплачено {_fmt_money(r['paid'])} RUB, "
            f"дата {r['date']}"
            for r in records[:5]
        )
        return (
            f"Оплаченные счета {paid_target} на {rep_date} "
            f"составляют {total} RUB по {count} счетам (расчёт: {expr}; {details})."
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
    if payload.get("ambiguous"):
        return _render_ambiguous_counterparty(payload, "обороты")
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


def _render_payment_draft(payload: dict[str, Any]) -> str:
    base = (
        f"Подготовлен черновик платёжного поручения {payload['draft_id']} "
        f"(ссылка: {payload['draft_uri']}, просмотр: {payload['review_endpoint']}; "
        f"статус: pending_human_approval, dry_run=true, НЕ проведён): "
        f"плательщик {payload['payer_name']} (сч. {payload['payer_account']}) → "
        f"получатель {payload['recipient_name']} (ИНН {payload['recipient_inn']}), "
        f"счёт {payload['invoice_number']} от {payload['invoice_date']} "
        f"(срок {payload['due_date']}), сумма к оплате {_fmt_money(payload['payment_amount'])} RUB "
        f"(остаток после оплаты: {_fmt_money(payload['remaining_after_payment'])} RUB), "
        f"дата платежа {payload['payment_date']}, назначение: «{payload['purpose']}». "
        f"Требуется ручное согласование: {', '.join(payload.get('approvers', []))}."
    )
    if payload.get("mutual_receivable_offset_warning"):
        base += f" {payload['mutual_receivable_offset_warning']}"
    return base


def _render_debt_snapshot(payload: dict[str, Any]) -> str:
    if payload.get("ambiguous"):
        q = payload.get("counterparty_query", "")
        cands = payload.get("candidates") or []
        cand_list = "; ".join(
            f"{c['name']} (ИНН {c['inn']}, тип {c.get('type', '-')})" for c in cands
        )
        return (
            f"Запрос «{q}» неоднозначен (MCP debt_snapshot): найдено {len(cands)} контрагента — "
            f"{cand_list}. Суммы задолженности не показаны, чтобы не выбрать случайную компанию; "
            "уточните полное наименование или ИНН."
        )
    rep_date = payload.get("reporting_date", "2026-07-31")
    if payload.get("scope") == "counterparty":
        return (
            f"Снимок задолженности (MCP debt_snapshot) по {payload['counterparty']} "
            f"(ИНН {payload['inn']}, тип {payload['type']}) на {rep_date}: "
            f"дебиторская задолженность (должен компании) — "
            f"{_fmt_money(payload['receivable_total'])} RUB; "
            f"кредиторская задолженность (компания должна) — "
            f"{_fmt_money(payload['payable_total'])} RUB; "
            f"нетто-позиция (ДЗ − КЗ) — {_fmt_money(payload['net_position'])} RUB."
        )
    return (
        f"Сводный снимок задолженности компании (MCP debt_snapshot) на {rep_date}: "
        f"общая ДЗ — {_fmt_money(payload['total_receivables'])} RUB "
        f"(просрочено {_fmt_money(payload['overdue_receivables'])} RUB, "
        f"{_fmt_money(payload['overdue_share_pct'])}%; >90 дн. — "
        f"{_fmt_money(payload['over_90_share_pct'])}%), "
        f"общая КЗ поставщикам — {_fmt_money(payload['total_payables'])} RUB "
        f"(просрочено {_fmt_money(payload['overdue_payables'])} RUB), "
        f"остаток на сч. 51 — {_fmt_money(payload['cash_51_balance'])} RUB, "
        f"оценочный резерв по ст. 266 НК РФ — {_fmt_money(payload['estimated_reserve'])} RUB "
        f"(допущение п. 4.2 УП: данные об обеспечении отсутствуют)."
    )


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
    if res.tool_name == "draft_payment":
        return _render_payment_draft(payload)
    if res.tool_name == "debt_snapshot":
        return _render_debt_snapshot(payload)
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


def _has_reserve_regulation(verified_doc_sources: list[DocumentSource]) -> bool:
    """Проверяет, затрагивают ли подтверждённые цитаты правила резерва по сомнительным долгам."""
    markers = (
        "резерв по сомнительным",
        "сомнительным долгам",
        "отчислений в резерв",
        "от 45 до 90",
        "от 45 дней",
    )
    for src in verified_doc_sources:
        haystack = f"{src.section} {src.quote}".casefold()
        if any(m in haystack for m in markers):
            return True
    return False


def _render_scoped_reserve_summary(rs: dict[str, Any]) -> str:
    total = _fmt_money(rs["total_reserve"])
    items = rs.get("items") or []
    if not items:
        return (
            "Оценочный резерв по сомнительным долгам по выборке ДЗ "
            f"(ст. 266 НК РФ, п. 4.3 УП): {total} RUB "
            "(просрочка менее 45 дней — резерв не формируется)."
        )
    parts = [
        f"{it['invoice']} ({it['counterparty']}, просрочка {it['overdue_days']} дн., "
        f"ставка {it['rate_pct']}%) → {_fmt_money(it['reserve'])} RUB"
        for it in items[:5]
    ]
    return (
        "Оценочный резерв по сомнительным долгам по выборке ДЗ "
        f"(ст. 266 НК РФ, п. 4.3 УП): {total} RUB ({'; '.join(parts)}). "
        "Допущение п. 4.2 УП: данные об обеспечении отсутствуют."
    )


def _entity_word_set(text: str) -> set[str]:
    core = strip_legal_form(normalize_name(text))
    return {
        tok.casefold().replace("ё", "е")
        for tok in re.findall(r"[а-яёa-z0-9]+", core, flags=re.IGNORECASE)
        if tok
    }


def _collect_resolved_identities(
    succeeded_targeted: list[ToolExecutionResult],
) -> tuple[set[str], set[str], set[str], list[set[str]]]:
    """Собирает точные идентификаторы найденных юрлиц: полные имена, ядра без ОПФ, ИНН, слова."""
    full_names: set[str] = set()
    core_names: set[str] = set()
    inns: set[str] = set()
    word_sets: list[set[str]] = []

    def add_name(raw: str) -> None:
        norm = normalize_name(raw)
        core = strip_legal_form(norm)
        if norm:
            full_names.add(norm)
        if core:
            core_names.add(core)
            ws = _entity_word_set(core)
            if ws:
                word_sets.append(ws)

    for res in succeeded_targeted:
        if not isinstance(res.payload, dict):
            continue
        for name in res.payload.get("matched_counterparties") or []:
            add_name(str(name))
        for rec in res.payload.get("records") or []:
            if not isinstance(rec, dict):
                continue
            for key in ("name", "counterparty"):
                if rec.get(key):
                    add_name(str(rec[key]))
            if rec.get("inn"):
                inns.add(str(rec["inn"]).strip())
    return full_names, core_names, inns, word_sets


def _is_same_legal_entity(
    failed_query: str,
    full_names: set[str],
    core_names: set[str],
    inns: set[str],
    word_sets: list[set[str]],
) -> bool:
    """Подтверждает эквивалентность только по точному имени, ядру без ОПФ, ИНН или полным словам.

    Пересечение 4-буквенных префиксов (например «торг» у ТоргСнаб и ТоргСервис) запрещено.
    """
    raw = failed_query.strip()
    if not raw:
        return False
    norm = normalize_name(raw)
    core = strip_legal_form(norm)
    digits = re.sub(r"\D", "", raw)

    if norm in full_names or (core and core in core_names):
        return True
    if digits and len(digits) in (10, 12) and digits in inns:
        return True

    q_words = _entity_word_set(core)
    if q_words and any(q_words.issubset(ws) for ws in word_sets):
        return True

    return False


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
    missing_subjects = [r.subject_query for r in ok_tools if r.subject_query]
    if missing_subjects:
        joined = ", ".join(dict.fromkeys(missing_subjects))
        if all(s.casefold().startswith(("счёт ", "счет ")) for s in missing_subjects):
            return f"Данные по запросу отсутствуют в выгрузке 1С (не найден {joined})."
        return f"Данные по запросу отсутствуют в выгрузке 1С (не найден объект: {joined})."
    return "Данные по запросу отсутствуют в выгрузке 1С и регламентах."


class ResponseAssembler:
    """Детерминированный сборщик `AskResponse` по принципу correct-by-construction.

    Свободный текст LLM (`answer` и `warnings`) никогда не копируется в итоговый ответ:
    - финансовые утверждения строятся исключительно из типизированных `ToolExecutionResult`;
    - регламентные утверждения строятся исключительно из дословных `DocumentSource`,
      подтверждённых `QuoteVerifier`;
    - `warnings` содержат только детерминированные системные/инструментальные предупреждения;
    - нефильтрованное расширение поиска после промаха по субъекту не подменяет `no_data`.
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
        rag_used = any(r.tool_name == "search_regulations" for r in ok_tools)

        # 1. Привязка доказательств к запрошенному субъекту (защита от расширения на всю БД)
        raw_data_ok = [r for r in ok_tools if r.tool_name != "search_regulations"]
        targeted_data = [r for r in raw_data_ok if r.subject_query]
        failed_targeted = [r for r in targeted_data if not r.has_data]
        succeeded_targeted = [r for r in targeted_data if r.has_data]

        unresolved_subjects: list[str] = []
        unresolved_failed_tools: list[ToolExecutionResult] = []
        if failed_targeted:
            if not succeeded_targeted:
                # Одиночный (или все) запрошенный субъект не найден:
                # отбрасываем нефильтрованные обзорные вызовы (весь справочник / общий итог).
                effective_data_tools: list[ToolExecutionResult] = []
                unresolved_failed_tools = list(failed_targeted)
                unresolved_subjects = list(
                    dict.fromkeys(r.subject_query for r in failed_targeted if r.subject_query)
                )
            else:
                # Есть успешные целевые вызовы: нефильтрованные обзорные вызовы не включаем.
                effective_data_tools = list(succeeded_targeted)
                full_names, core_names, inns, word_sets = _collect_resolved_identities(
                    succeeded_targeted
                )
                for f_res in failed_targeted:
                    fq = f_res.subject_query or ""
                    # Считаем субъект разрешённым только при однозначном совпадении имени/ИНН
                    if not _is_same_legal_entity(fq, full_names, core_names, inns, word_sets):
                        unresolved_failed_tools.append(f_res)
                        if f_res.subject_query:
                            unresolved_subjects.append(f_res.subject_query)
                unresolved_subjects = list(dict.fromkeys(unresolved_subjects))
        else:
            effective_data_tools = [r for r in raw_data_ok if r.has_data]

        ambiguous_targeted = [
            r
            for r in targeted_data
            if isinstance(r.payload, dict) and r.payload.get("ambiguous")
        ]
        if ambiguous_targeted and not failed_targeted:
            effective_data_tools = list(succeeded_targeted)

        # 2. Детерминированный сбор расчётов, табличных источников и системных предупреждений
        calculations: list[Calculation] = []
        data_ids_by_file: dict[str, list[str]] = {}

        for res in failed_tools:
            warnings.extend(res.warnings)
            if res.error:
                warnings.append(res.error)

        for res in unresolved_failed_tools:
            warnings.extend(res.warnings)

        for res in effective_data_tools:
            warnings.extend(res.warnings)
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

        # 3. Дословная верификация и расширение цитат до полного пункта регламента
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

        # 4. Полный сбой инструментов -> error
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

        # 5. Ответ без вызова инструментов -> только безопасный no_data или error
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

        # 6. Запрошенный субъект(ы) не найден и нет подтверждённых данных/RAG -> честный no_data
        if not effective_data_tools and not rag_used:
            if llm_payload.status != "no_data":
                warnings.append(
                    "Инструменты не нашли данных; статус скорректирован на no_data."
                )
            refusal_basis = unresolved_failed_tools or ok_tools
            return AskResponse(
                answer=_build_deterministic_no_data_answer(refusal_basis),
                status="no_data",
                calculations=[],
                sources=[],
                warnings=list(dict.fromkeys(w for w in warnings if w)),
            )

        # 7. Детерминированная сборка ответа из подтверждённых data-инструментов и RAG-выдержек
        answer_sections: list[str] = []
        seen_rendered: set[str] = set()
        for res in effective_data_tools:
            rendered = _render_data_tool_summary(res)
            if rendered and rendered not in seen_rendered:
                seen_rendered.add(rendered)
                answer_sections.append(rendered)

        # Композиционный расчёт резерва по сомнительным долгам по выборке ДЗ:
        # если модель вызвала query_receivables + search_regulations по правилам резерва,
        # но не вызывала специализированный calculate_reserve_and_kpis — считаем кодом
        # в Decimal (ROUND_HALF_UP) независимо от имени контрагента или формулировки вопроса.
        has_dedicated_reserve = any(
            r.tool_name == "calculate_reserve_and_kpis"
            or (
                r.tool_name == "debt_snapshot"
                and isinstance(r.payload, dict)
                and r.payload.get("scope") == "company"
            )
            for r in effective_data_tools
        )
        if not has_dedicated_reserve and _has_reserve_regulation(verified_doc_sources):
            for res in effective_data_tools:
                if res.tool_name != "query_receivables" or not isinstance(res.payload, dict):
                    continue
                rs = res.payload.get("reserve_summary")
                if not isinstance(rs, dict) or not res.payload.get("records"):
                    continue
                total_res = round_money(Decimal(str(rs["total_reserve"])))
                rec_ids = list(rs.get("record_ids", []))
                calculations.append(
                    Calculation(
                        operation="doubtful_debt_reserve",
                        expression=str(rs.get("expression", f"{total_res:.2f}")),
                        result=total_res,
                        currency="RUB",
                        description=(
                            "Оценочный резерв по сомнительным долгам по выборке ДЗ "
                            "(ст. 266 НК РФ, п. 4.3 УП, допущение п. 4.2 УП)"
                        ),
                        source_file="receivables.csv",
                        record_ids=rec_ids,
                    )
                )
                sec_text = _render_scoped_reserve_summary(rs)
                if sec_text not in seen_rendered:
                    seen_rendered.add(sec_text)
                    answer_sections.append(sec_text)
                if total_res > Decimal("0.00") and rs.get("data_limitation"):
                    warnings.append(str(rs["data_limitation"]))

        if unresolved_subjects:
            answer_sections.append(
                f"Данные отсутствуют по субъекту: {', '.join(unresolved_subjects)}."
            )

        footer = _render_data_sources_footer(data_sources)
        if footer and effective_data_tools:
            answer_sections.append(footer)

        has_verified_data = bool(effective_data_tools or calculations or data_sources)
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

        if (failed_tools or unresolved_subjects or ambiguous_targeted) and status == "ok":
            status = "partial"

        # Если модель явно указала неполноту покрытия (partial / no_data),
        # не затираем это на "ok": честно помечаем ответ как partial с системным предупреждением.
        if json_valid and llm_payload.status in ("partial", "no_data") and status == "ok":
            status = "partial"
            gap_note = (
                "Часть запрошенных сведений отсутствует в выгрузке 1С (01.01.2026–31.07.2026) "
                "или регламентах; приведены только подтверждённые смежные данные."
            )
            warnings.append(gap_note)
            answer_sections.append(gap_note)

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
