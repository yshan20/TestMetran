"""Read-only SQL-репозиторий по финансовым данным 1С.

Все запросы строго параметризованы; произвольный SQL от LLM невозможен.
Вся денежная арифметика выполняется в Decimal.
Агрегация, фильтрация и ранжирование всегда выполняются по полной выборке;
параметр `limit` ограничивает только размер возвращаемого списка детализации `records`.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections import defaultdict
from datetime import date
from decimal import Decimal
from typing import Any

from fin_agent.data_layer.money import build_sum_expression, round_money, sum_money, to_decimal

LEGAL_PREFIX_RE = re.compile(r"^(ооо|ао|пао|зао|ип)\s+", re.IGNORECASE)
QUOTE_CHARS_RE = re.compile(r'[«»"\'`„“]')
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_iso_date(value: str | None, field_name: str) -> str | None:
    """Строго проверяет формат даты YYYY-MM-DD (защита от неверного лексикографического фильтра)."""
    if value is None:
        return None
    cleaned = value.strip()
    if not ISO_DATE_RE.match(cleaned):
        raise ValueError(
            f"Параметр '{field_name}' должен быть датой в формате YYYY-MM-DD, получено: {value!r}."
        )
    date.fromisoformat(cleaned)
    return cleaned


def validate_date_range(
    start: str | None, end: str | None, start_name: str, end_name: str
) -> None:
    if start and end and start > end:
        raise ValueError(
            f"Некорректный диапазон дат: '{start_name}' ({start}) позже '{end_name}' ({end})."
        )

RESERVE_COLLATERAL_LIMITATION = (
    "Допущение и ограничение данных (п. 4.2 Учётной политики, docs/uchet_politika.md): "
    "в выгрузке 1С (receivables.csv) отсутствует признак наличия обеспечения "
    "(залога, поручительства или банковской гарантии). Сумма резерва является "
    "оценочной (верхняя граница) в допущении, что просроченная задолженность не обеспечена."
)


def normalize_name(value: str) -> str:
    cleaned = QUOTE_CHARS_RE.sub("", value).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.casefold()


def strip_legal_form(value: str) -> str:
    return LEGAL_PREFIX_RE.sub("", normalize_name(value)).strip()


def compute_doubtful_debt_reserve(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Считает оценочный резерв по сомнительным долгам (п. 4.3 УП, ROUND_HALF_UP) по выборке ДЗ."""
    items: list[dict[str, Any]] = []
    reserve_terms: list[Decimal] = []
    reserve_ids: list[str] = []
    all_ids: list[str] = []

    for rec in records:
        inv = str(rec["invoice"])
        all_ids.append(inv)
        days = int(rec["overdue_days"])
        amt = round_money(to_decimal(rec["amount"]))
        if 45 <= days <= 90:
            rate_pct = 50
            res = round_money(amt * Decimal("0.5"))
        elif days > 90:
            rate_pct = 100
            res = round_money(amt)
        else:
            continue
        items.append(
            {
                "invoice": inv,
                "counterparty": str(rec.get("counterparty", "")),
                "overdue_days": days,
                "amount": amt,
                "rate_pct": rate_pct,
                "reserve": res,
            }
        )
        reserve_terms.append(res)
        reserve_ids.append(inv)

    total_reserve = sum_money(reserve_terms)
    if len(items) == 1:
        it = items[0]
        factor = "0.50" if it["rate_pct"] == 50 else "1.00"
        expression = f"{it['amount']:.2f} * {factor}"
    elif items:
        expression = build_sum_expression(reserve_terms, max_terms=max(8, len(reserve_terms)))
    else:
        expression = "0.00"

    return {
        "total_reserve": total_reserve,
        "expression": expression,
        "items": items,
        "record_ids": reserve_ids or all_ids,
        "data_limitation": RESERVE_COLLATERAL_LIMITATION,
    }


class SqliteFinanceRepository:
    """Реализация `FinanceRepositoryProtocol` поверх read-only SQLite."""

    DATA_PERIOD = "2026-01-01..2026-07-31"
    MAX_DETAIL_LIMIT = 100
    MAX_SCAN_ROWS = 10_000

    def __init__(self, conn: sqlite3.Connection, reporting_date: date) -> None:
        self._conn = conn
        self._reporting_date = reporting_date
        self._lock = threading.RLock()

    def _fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _clamp_detail_limit(self, limit: int) -> int:
        return max(1, min(int(limit), self.MAX_DETAIL_LIMIT))

    def resolve_counterparties(self, query: str) -> list[dict[str, Any]]:
        """Нечётко находит контрагентов по названию (с/без ОПФ и кавычек) или ИНН."""
        q_norm = normalize_name(query)
        q_core = strip_legal_form(query)
        if not q_norm:
            return []

        rows = self._fetchall("SELECT name, inn, type, region, manager FROM counterparties")
        exact: list[dict[str, Any]] = []
        partial: list[dict[str, Any]] = []

        for r in rows:
            item = dict(r)
            name_norm = normalize_name(r["name"])
            name_core = strip_legal_form(r["name"])
            if q_norm == r["inn"] or q_norm == name_norm or (q_core and q_core == name_core):
                exact.append(item)
            elif q_norm in name_norm or (q_core and q_core in name_core):
                partial.append(item)

        return exact if exact else partial

    def _resolve_filter_names(
        self, counterparty: str | None
    ) -> tuple[list[str] | None, list[dict[str, Any]], bool]:
        """Возвращает (список имён или None без фильтра, найденные карточки, флаг found)."""
        if not counterparty:
            return None, [], True
        matches = self.resolve_counterparties(counterparty)
        if not matches:
            return [], [], False
        return [m["name"] for m in matches], matches, True

    @staticmethod
    def _ambiguous_counterparty_result(
        counterparty: str,
        matches: list[dict[str, Any]],
        file_name: str,
    ) -> dict[str, Any]:
        candidates = [
            {
                "name": c["name"],
                "inn": c["inn"],
                "type": c["type"],
                "region": c["region"],
                "manager": c["manager"],
            }
            for c in matches
        ]
        cand_desc = ", ".join(f"{c['name']} (ИНН {c['inn']})" for c in matches)
        return {
            "found": False,
            "ambiguous": True,
            "counterparty_query": counterparty,
            "candidates": candidates,
            "candidate_inns": [c["inn"] for c in matches],
            "message": (
                f"Запрос '{counterparty}' неоднозначен: найдено {len(matches)} "
                f"контрагента ({cand_desc}). Уточните полное наименование или ИНН."
            ),
            "count": 0,
            "returned_count": 0,
            "truncated": False,
            "records": [],
            "total": Decimal("0.00"),
            "grand_total": Decimal("0.00"),
            "expression": "0.00",
            "grouped": None,
            "record_ids": [c["inn"] for c in matches],
            "file": file_name,
        }

    def query_receivables(
        self,
        counterparty: str | None = None,
        status: str | None = None,
        min_overdue_days: int | None = None,
        max_overdue_days: int | None = None,
        manager: str | None = None,
        region: str | None = None,
        group_by: str | None = None,
        top_n: int | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        names, matched_cps, found = self._resolve_filter_names(counterparty)
        if not found:
            return {
                "found": False,
                "counterparty_query": counterparty,
                "message": f"Контрагент '{counterparty}' не найден в справочнике.",
                "count": 0,
                "returned_count": 0,
                "truncated": False,
                "records": [],
                "total": Decimal("0.00"),
                "grand_total": Decimal("0.00"),
                "expression": "0.00",
                "grouped": None,
                "record_ids": [],
                "file": "receivables.csv",
            }
        if counterparty and len(matched_cps) > 1:
            return self._ambiguous_counterparty_result(
                counterparty, matched_cps, "receivables.csv"
            )

        clauses: list[str] = ["1=1"]
        params: list[Any] = []

        if names:
            placeholders = ",".join("?" for _ in names)
            clauses.append(f"r.counterparty IN ({placeholders})")
            params.extend(names)
        if status in ("current", "overdue"):
            clauses.append("r.status = ?")
            params.append(status)
        if min_overdue_days is not None:
            clauses.append("r.overdue_days >= ?")
            params.append(int(min_overdue_days))
        if max_overdue_days is not None:
            clauses.append("r.overdue_days <= ?")
            params.append(int(max_overdue_days))

        # Сканируем полную выборку (без detail limit), чтобы фильтры, суммы и топ-N были точны
        sql = f"""
            SELECT
                r.invoice, r.counterparty, r.contract, r.amount_text,
                r.invoice_date, r.overdue_days, r.status,
                c.inn, c.manager, c.region, c.type AS counterparty_type
            FROM receivables r
            LEFT JOIN counterparties c ON c.name = r.counterparty
            WHERE {' AND '.join(clauses)}
            ORDER BY r.amount_num DESC, r.invoice ASC
            LIMIT ?
        """
        params.append(self.MAX_SCAN_ROWS)
        rows = self._fetchall(sql, tuple(params))

        # Регистронезависимая фильтрация кириллицы по полной выборке
        filtered_rows = []
        for r in rows:
            if manager and normalize_name(manager) not in normalize_name(r["manager"] or ""):
                continue
            if region and normalize_name(region) not in normalize_name(r["region"] or ""):
                continue
            filtered_rows.append(r)

        all_records = [
            {
                "invoice": r["invoice"],
                "counterparty": r["counterparty"],
                "contract": r["contract"],
                "amount": round_money(to_decimal(r["amount_text"])),
                "invoice_date": r["invoice_date"],
                "overdue_days": int(r["overdue_days"]),
                "status": r["status"],
                "manager": r["manager"],
                "region": r["region"],
            }
            for r in filtered_rows
        ]

        all_amounts = [rec["amount"] for rec in all_records]
        grand_total = sum_money(all_amounts)
        total = grand_total
        expression = build_sum_expression(all_amounts)
        record_ids = [rec["invoice"] for rec in all_records]
        scoped_records = all_records

        grouped: list[dict[str, Any]] | None = None
        if group_by in ("counterparty", "manager", "region", "status"):
            bucket_amounts: dict[str, list[Decimal]] = defaultdict(list)
            bucket_ids: dict[str, list[str]] = defaultdict(list)
            for rec in all_records:
                key = str(rec[group_by] or "Не указано")
                bucket_amounts[key].append(rec["amount"])
                bucket_ids[key].append(rec["invoice"])

            grouped = [
                {
                    group_by: key,
                    "total": sum_money(vals),
                    "expression": build_sum_expression(vals),
                    "count": len(vals),
                    "record_ids": bucket_ids[key],
                }
                for key, vals in bucket_amounts.items()
            ]
            grouped.sort(key=lambda x: (-x["total"], str(x[group_by])))
            if top_n is not None and top_n > 0:
                grouped = grouped[:top_n]
            record_ids = [inv for grp in grouped for inv in grp["record_ids"]]
            selected_set = set(record_ids)
            scoped_records = [rec for rec in all_records if rec["invoice"] in selected_set]
            total = sum_money(grp["total"] for grp in grouped)
            expression = build_sum_expression([grp["total"] for grp in grouped])

        detail_limit = self._clamp_detail_limit(limit)
        detail_records = scoped_records[:detail_limit]
        reserve_summary = (
            compute_doubtful_debt_reserve(scoped_records) if grouped is None else None
        )

        return {
            "found": True,
            "reporting_date": self._reporting_date.isoformat(),
            "matched_counterparties": [m["name"] for m in matched_cps],
            "count": len(scoped_records),
            "total_count": len(all_records),
            "returned_count": len(detail_records),
            "truncated": len(scoped_records) > len(detail_records),
            "total": total,
            "grand_total": grand_total,
            "expression": expression,
            "records": detail_records,
            "grouped": grouped,
            "record_ids": record_ids,
            "reserve_summary": reserve_summary,
            "file": "receivables.csv",
        }

    def query_payables(
        self,
        counterparty: str | None = None,
        status: str | None = None,
        due_from: str | None = None,
        due_to: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        group_by: str | None = None,
        top_n: int | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        names, matched_cps, found = self._resolve_filter_names(counterparty)
        if not found:
            return {
                "found": False,
                "counterparty_query": counterparty,
                "message": f"Поставщик '{counterparty}' не найден в справочнике.",
                "count": 0,
                "returned_count": 0,
                "truncated": False,
                "records": [],
                "total": Decimal("0.00"),
                "grand_total": Decimal("0.00"),
                "expression": "0.00",
                "grouped": None,
                "record_ids": [],
                "file": "invoices_received.csv",
            }
        if counterparty and len(matched_cps) > 1:
            return self._ambiguous_counterparty_result(
                counterparty, matched_cps, "invoices_received.csv"
            )

        clauses: list[str] = ["remaining_num > 0"]
        params: list[Any] = []
        amount_field = "remaining"
        order_col = "remaining_num"

        if names:
            placeholders = ",".join("?" for _ in names)
            clauses.append(f"counterparty IN ({placeholders})")
            params.extend(names)
        if status in ("pending", "overdue", "paid"):
            if status == "paid":
                clauses = [c for c in clauses if c != "remaining_num > 0"]
                amount_field = "paid"
                order_col = "paid_num"
            clauses.append("status = ?")
            params.append(status)
        due_from = validate_iso_date(due_from, "due_from")
        due_to = validate_iso_date(due_to, "due_to")
        date_from = validate_iso_date(date_from, "date_from")
        date_to = validate_iso_date(date_to, "date_to")
        validate_date_range(due_from, due_to, "due_from", "due_to")
        validate_date_range(date_from, date_to, "date_from", "date_to")

        if due_from:
            clauses.append("due_date >= ?")
            params.append(due_from)
        if due_to:
            clauses.append("due_date <= ?")
            params.append(due_to)
        if date_from:
            clauses.append("date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("date <= ?")
            params.append(date_to)

        sql = f"""
            SELECT number, date, counterparty, amount_text, paid_text, remaining_text,
                   term_days, due_date, status, overdue_days
            FROM invoices_received
            WHERE {' AND '.join(clauses)}
            ORDER BY {order_col} DESC, number ASC
            LIMIT ?
        """
        params.append(self.MAX_SCAN_ROWS)
        rows = self._fetchall(sql, tuple(params))

        all_records = [
            {
                "number": r["number"],
                "date": r["date"],
                "counterparty": r["counterparty"],
                "amount": round_money(to_decimal(r["amount_text"])),
                "paid": round_money(to_decimal(r["paid_text"])),
                "remaining": round_money(to_decimal(r["remaining_text"])),
                "term_days": int(r["term_days"]),
                "due_date": r["due_date"],
                "status": r["status"],
                "overdue_days": int(r["overdue_days"]),
            }
            for r in rows
        ]

        all_values = [rec[amount_field] for rec in all_records]
        grand_total = sum_money(all_values)
        total = grand_total
        expression = build_sum_expression(all_values)
        record_ids = [rec["number"] for rec in all_records]
        scoped_records = all_records

        grouped: list[dict[str, Any]] | None = None
        if group_by in ("counterparty", "status"):
            bucket_vals: dict[str, list[Decimal]] = defaultdict(list)
            bucket_ids: dict[str, list[str]] = defaultdict(list)
            for rec in all_records:
                key = str(rec[group_by])
                bucket_vals[key].append(rec[amount_field])
                bucket_ids[key].append(rec["number"])
            grouped = [
                {
                    group_by: key,
                    "total": sum_money(vals),
                    "expression": build_sum_expression(vals),
                    "count": len(vals),
                    "record_ids": bucket_ids[key],
                }
                for key, vals in bucket_vals.items()
            ]
            grouped.sort(key=lambda x: (-x["total"], str(x[group_by])))
            if top_n is not None and top_n > 0:
                grouped = grouped[:top_n]
            record_ids = [inv for grp in grouped for inv in grp["record_ids"]]
            selected_set = set(record_ids)
            scoped_records = [rec for rec in all_records if rec["number"] in selected_set]
            total = sum_money(grp["total"] for grp in grouped)
            expression = build_sum_expression([grp["total"] for grp in grouped])

        detail_limit = self._clamp_detail_limit(limit)
        detail_records = scoped_records[:detail_limit]

        return {
            "found": True,
            "reporting_date": self._reporting_date.isoformat(),
            "amount_field": amount_field,
            "matched_counterparties": [m["name"] for m in matched_cps],
            "count": len(scoped_records),
            "total_count": len(all_records),
            "returned_count": len(detail_records),
            "truncated": len(scoped_records) > len(detail_records),
            "total": total,
            "grand_total": grand_total,
            "expression": expression,
            "records": detail_records,
            "grouped": grouped,
            "record_ids": record_ids,
            "file": "invoices_received.csv",
        }

    def query_turnovers(
        self,
        flow: str,
        date_from: str | None = None,
        date_to: str | None = None,
        counterparty: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Считает обороты по первичным документам за произвольный период по полной выборке."""
        names, matched_cps, found = self._resolve_filter_names(counterparty)
        if not found:
            return {
                "found": False,
                "counterparty_query": counterparty,
                "message": f"Контрагент '{counterparty}' не найден в справочнике.",
                "count": 0,
                "returned_count": 0,
                "truncated": False,
                "records": [],
                "total": Decimal("0.00"),
                "expression": "0.00",
                "record_ids": [],
                "file": "invoices_issued.csv",
            }
        if counterparty and len(matched_cps) > 1:
            return self._ambiguous_counterparty_result(
                counterparty, matched_cps, "counterparties.csv"
            )

        date_from = validate_iso_date(date_from, "date_from")
        date_to = validate_iso_date(date_to, "date_to")
        validate_date_range(date_from, date_to, "date_from", "date_to")

        clauses: list[str] = ["1=1"]
        params: list[Any] = []
        if names:
            placeholders = ",".join("?" for _ in names)
            clauses.append(f"counterparty IN ({placeholders})")
            params.extend(names)
        if date_from:
            clauses.append("date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("date <= ?")
            params.append(date_to)

        if flow == "62_dt_issued":
            table, file_name = "invoices_issued", "invoices_issued.csv"
            if status in ("paid", "pending", "overdue"):
                clauses.append("status = ?")
                params.append(status)
            sql = f"""
                SELECT number, date, counterparty, amount_text, status, paid_text, due_date
                FROM {table}
                WHERE {' AND '.join(clauses)}
                ORDER BY date ASC, number ASC
                LIMIT ?
            """
        elif flow == "60_ct_received":
            table, file_name = "invoices_received", "invoices_received.csv"
            if status in ("paid", "pending", "overdue"):
                clauses.append("status = ?")
                params.append(status)
            sql = f"""
                SELECT number, date, counterparty, amount_text, status, paid_text, due_date
                FROM {table}
                WHERE {' AND '.join(clauses)}
                ORDER BY date ASC, number ASC
                LIMIT ?
            """
        elif flow in ("62_ct_payments", "60_dt_payments"):
            file_name = "payments.csv"
            direction = "incoming" if flow == "62_ct_payments" else "outgoing"
            clauses.append("direction = ?")
            params.append(direction)
            sql = f"""
                SELECT number, date, counterparty, amount_text, purpose, invoice_number
                FROM payments
                WHERE {' AND '.join(clauses)}
                ORDER BY date ASC, number ASC
                LIMIT ?
            """
        else:
            return {
                "found": False,
                "message": f"Неизвестный тип оборота: '{flow}'.",
                "count": 0,
                "returned_count": 0,
                "truncated": False,
                "records": [],
                "total": Decimal("0.00"),
                "expression": "0.00",
                "record_ids": [],
                "file": "account_balances.csv",
            }

        params.append(self.MAX_SCAN_ROWS)
        rows = self._fetchall(sql, tuple(params))

        all_records: list[dict[str, Any]] = []
        all_amounts: list[Decimal] = []
        for r in rows:
            amt = round_money(to_decimal(r["amount_text"]))
            all_amounts.append(amt)
            rec = dict(r)
            rec["amount"] = amt
            rec.pop("amount_text", None)
            if "paid_text" in rec:
                rec["paid"] = round_money(to_decimal(rec.pop("paid_text")))
            all_records.append(rec)

        detail_limit = self._clamp_detail_limit(limit)
        detail_records = all_records[:detail_limit]

        return {
            "found": True,
            "flow": flow,
            "period_filter": {"date_from": date_from, "date_to": date_to},
            "data_available_period": self.DATA_PERIOD,
            "matched_counterparties": [m["name"] for m in matched_cps],
            "count": len(all_records),
            "total_count": len(all_records),
            "returned_count": len(detail_records),
            "truncated": len(all_records) > len(detail_records),
            "total": sum_money(all_amounts),
            "expression": build_sum_expression(all_amounts),
            "records": detail_records,
            "record_ids": [rec["number"] for rec in all_records],
            "file": file_name,
        }

    def get_account_balances(self, account: str | None = None) -> dict[str, Any]:
        """Возвращает ОСВ из account_balances.csv за весь отчётный период 01.01–31.07.2026."""
        if account:
            cleaned = account.strip()
            rows = self._fetchall(
                """
                SELECT account, balance_start_dt, balance_start_ct,
                       turnover_dt, turnover_ct, balance_end_dt, balance_end_ct
                FROM account_balances
                WHERE account = ? OR account LIKE ?
                ORDER BY account ASC
                """,
                (cleaned, f"{cleaned}.%"),
            )
        else:
            rows = self._fetchall(
                """
                SELECT account, balance_start_dt, balance_start_ct,
                       turnover_dt, turnover_ct, balance_end_dt, balance_end_ct
                FROM account_balances
                ORDER BY account ASC
                """
            )

        records = [
            {
                "account": r["account"],
                "balance_start_dt": round_money(to_decimal(r["balance_start_dt"])),
                "balance_start_ct": round_money(to_decimal(r["balance_start_ct"])),
                "turnover_dt": round_money(to_decimal(r["turnover_dt"])),
                "turnover_ct": round_money(to_decimal(r["turnover_ct"])),
                "balance_end_dt": round_money(to_decimal(r["balance_end_dt"])),
                "balance_end_ct": round_money(to_decimal(r["balance_end_ct"])),
            }
            for r in rows
        ]
        return {
            "found": len(records) > 0,
            "period": self.DATA_PERIOD,
            "note": (
                "ОСВ содержит агрегированные итоги за весь период 01.01.2026–31.07.2026 "
                "без разбивки по месяцам и кварталам."
            ),
            "records": records,
            "record_ids": [r["account"] for r in records],
            "file": "account_balances.csv",
        }

    def lookup_counterparty(
        self,
        query: str | None = None,
        cp_type: str | None = None,
        region: str | None = None,
        manager: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        if query:
            candidates = self.resolve_counterparties(query)
        else:
            candidates = [
                dict(r)
                for r in self._fetchall(
                    "SELECT name, inn, type, region, manager FROM counterparties ORDER BY name"
                )
            ]

        filtered: list[dict[str, Any]] = []
        for c in candidates:
            if cp_type and c["type"] != cp_type:
                continue
            if region and normalize_name(region) not in normalize_name(c["region"]):
                continue
            if manager and normalize_name(manager) not in normalize_name(c["manager"]):
                continue
            filtered.append(c)

        total_count = len(filtered)
        detail_slice = filtered[: self._clamp_detail_limit(limit)]

        enriched: list[dict[str, Any]] = []
        for c in detail_slice:
            rec_rows = self._fetchall(
                "SELECT invoice, amount_text, status, overdue_days FROM receivables "
                "WHERE counterparty = ?",
                (c["name"],),
            )
            pay_rows = self._fetchall(
                "SELECT number, remaining_text, status, due_date FROM invoices_received "
                "WHERE counterparty = ? AND remaining_num > 0",
                (c["name"],),
            )
            receivable_total = sum_money(to_decimal(r["amount_text"]) for r in rec_rows)
            payable_total = sum_money(to_decimal(r["remaining_text"]) for r in pay_rows)
            enriched.append(
                {
                    **c,
                    "receivable_total": receivable_total,
                    "receivable_invoices": [r["invoice"] for r in rec_rows],
                    "payable_total": payable_total,
                    "payable_invoices": [r["number"] for r in pay_rows],
                }
            )

        return {
            "found": total_count > 0,
            "count": total_count,
            "total_count": total_count,
            "returned_count": len(enriched),
            "truncated": total_count > len(enriched),
            "records": enriched,
            "record_ids": [c["inn"] for c in filtered],
            "file": "counterparties.csv",
        }

    def calculate_reserve_and_kpis(self) -> dict[str, Any]:
        """Рассчитывает оценочный резерв по сомнительным долгам (п. 4.2–4.3 УП) и KPI ДЗ."""
        rows = self._fetchall(
            """
            SELECT invoice, counterparty, amount_text, overdue_days, status
            FROM receivables
            ORDER BY overdue_days DESC, invoice ASC
            """
        )
        all_amounts: list[Decimal] = []
        overdue_amounts: list[Decimal] = []
        overdue_ids: list[str] = []
        bucket_50: list[dict[str, Any]] = []
        bucket_100: list[dict[str, Any]] = []
        reserve_terms: list[Decimal] = []
        reserve_ids: list[str] = []

        for r in rows:
            amt = round_money(to_decimal(r["amount_text"]))
            days = int(r["overdue_days"])
            all_amounts.append(amt)
            if r["status"] == "overdue":
                overdue_amounts.append(amt)
                overdue_ids.append(r["invoice"])
            if 45 <= days <= 90:
                res = round_money(amt * Decimal("0.5"))
                bucket_50.append(
                    {
                        "invoice": r["invoice"],
                        "counterparty": r["counterparty"],
                        "overdue_days": days,
                        "amount": amt,
                        "rate_pct": 50,
                        "reserve": res,
                    }
                )
                reserve_terms.append(res)
                reserve_ids.append(r["invoice"])
            elif days > 90:
                res = round_money(amt)
                bucket_100.append(
                    {
                        "invoice": r["invoice"],
                        "counterparty": r["counterparty"],
                        "overdue_days": days,
                        "amount": amt,
                        "rate_pct": 100,
                        "reserve": res,
                    }
                )
                reserve_terms.append(res)
                reserve_ids.append(r["invoice"])

        total_dz = sum_money(all_amounts)
        overdue_dz = sum_money(overdue_amounts)
        over_90_dz = sum_money(item["amount"] for item in bucket_100)
        total_reserve = sum_money(reserve_terms)

        overdue_share = (
            round_money((overdue_dz / total_dz) * Decimal("100"))
            if total_dz > 0
            else Decimal("0.00")
        )
        over_90_share = (
            round_money((over_90_dz / total_dz) * Decimal("100"))
            if total_dz > 0
            else Decimal("0.00")
        )

        return {
            "found": True,
            "reporting_date": self._reporting_date.isoformat(),
            "is_estimated": True,
            "collateral_data_available": False,
            "data_limitation": RESERVE_COLLATERAL_LIMITATION,
            "total_receivables": total_dz,
            "total_receivables_expression": build_sum_expression(
                all_amounts, max_terms=max(8, len(all_amounts))
            ),
            "overdue_receivables": overdue_dz,
            "overdue_receivables_expression": build_sum_expression(
                overdue_amounts, max_terms=max(8, len(overdue_amounts))
            ),
            "overdue_record_ids": overdue_ids,
            "over_90_days_receivables": over_90_dz,
            "overdue_share_pct": overdue_share,
            "over_90_share_pct": over_90_share,
            "reserve_50_items": bucket_50,
            "reserve_100_items": bucket_100,
            "total_reserve": total_reserve,
            "reserve_expression": build_sum_expression(reserve_terms),
            "reserve_record_ids": reserve_ids,
            "all_record_ids": [r["invoice"] for r in rows],
            "file": "receivables.csv",
        }

    def get_received_invoice_for_draft(self, invoice_number: str) -> dict[str, Any]:
        """Возвращает проверенные реквизиты входящего счёта поставщика для черновика платежа."""
        cleaned = invoice_number.strip()
        inv_rows = self._fetchall(
            """
            SELECT number, date, counterparty, amount_text, paid_text, remaining_text,
                   term_days, due_date, status, overdue_days
            FROM invoices_received
            WHERE number = ?
            """,
            (cleaned,),
        )
        if not inv_rows:
            return {"found": False, "invoice_number": cleaned}

        inv = inv_rows[0]
        cp_rows = self._fetchall(
            "SELECT name, inn, type, region, manager FROM counterparties WHERE name = ?",
            (inv["counterparty"],),
        )
        if not cp_rows:
            return {"found": False, "invoice_number": cleaned}
        cp = cp_rows[0]

        bal_rows = self._fetchall(
            "SELECT balance_end_dt FROM account_balances WHERE account = '51'"
        )
        cash_51 = (
            round_money(to_decimal(bal_rows[0]["balance_end_dt"]))
            if bal_rows
            else Decimal("0.00")
        )

        # Проверяем наличие встречной ДЗ (актуально для контрагентов типа both, например ООО Вектор)
        rec_rows = self._fetchall(
            "SELECT invoice, amount_text, overdue_days, status FROM receivables "
            "WHERE counterparty = ?",
            (inv["counterparty"],),
        )
        mutual_dz = sum_money(to_decimal(r["amount_text"]) for r in rec_rows)
        mutual_ids = [r["invoice"] for r in rec_rows]

        return {
            "found": True,
            "invoice_number": inv["number"],
            "invoice_date": inv["date"],
            "due_date": inv["due_date"],
            "status": inv["status"],
            "overdue_days": int(inv["overdue_days"]),
            "invoice_amount": round_money(to_decimal(inv["amount_text"])),
            "already_paid": round_money(to_decimal(inv["paid_text"])),
            "remaining": round_money(to_decimal(inv["remaining_text"])),
            "recipient_name": cp["name"],
            "recipient_inn": cp["inn"],
            "recipient_type": cp["type"],
            "cash_51_balance": cash_51,
            "mutual_receivable_total": mutual_dz,
            "mutual_receivable_ids": mutual_ids,
        }

    def get_debt_snapshot(self, counterparty: str | None = None) -> dict[str, Any]:
        """Сводный снимок задолженности (ДЗ, КЗ, остаток сч. 51, резерв) для MCP `debt_snapshot`."""
        if counterparty:
            matches = self.resolve_counterparties(counterparty)
            if not matches:
                return {
                    "found": False,
                    "ambiguous": False,
                    "scope": "counterparty",
                    "counterparty_query": counterparty,
                    "message": f"Контрагент '{counterparty}' не найден в справочнике.",
                    "record_ids": [],
                }
            if len(matches) > 1:
                candidates = [
                    {
                        "name": c["name"],
                        "inn": c["inn"],
                        "type": c["type"],
                        "region": c["region"],
                        "manager": c["manager"],
                    }
                    for c in matches
                ]
                cand_desc = ", ".join(f"{c['name']} (ИНН {c['inn']})" for c in matches)
                return {
                    "found": False,
                    "ambiguous": True,
                    "scope": "counterparty",
                    "counterparty_query": counterparty,
                    "candidates": candidates,
                    "candidate_inns": [c["inn"] for c in matches],
                    "message": (
                        f"Запрос '{counterparty}' неоднозначен: найдено {len(matches)} "
                        f"контрагента ({cand_desc}). Уточните полное наименование или ИНН."
                    ),
                    "record_ids": [c["inn"] for c in matches],
                }
            cp = matches[0]
            rec = self.query_receivables(counterparty=cp["name"])
            pay = self.query_payables(counterparty=cp["name"])
            net = round_money(rec["total"] - pay["total"])
            return {
                "found": True,
                "ambiguous": False,
                "scope": "counterparty",
                "reporting_date": self._reporting_date.isoformat(),
                "counterparty": cp["name"],
                "inn": cp["inn"],
                "type": cp["type"],
                "region": cp["region"],
                "manager": cp["manager"],
                "receivable_total": rec["total"],
                "receivable_expression": rec["expression"],
                "receivable_ids": rec["record_ids"],
                "payable_total": pay["total"],
                "payable_expression": pay["expression"],
                "payable_ids": pay["record_ids"],
                "net_position": net,
            }

        reserve = self.calculate_reserve_and_kpis()
        payables = self.query_payables()
        overdue_payables = self.query_payables(status="overdue")
        bal51 = self.get_account_balances(account="51")
        cash_51 = (
            bal51["records"][0]["balance_end_dt"] if bal51["records"] else Decimal("0.00")
        )
        return {
            "found": True,
            "scope": "company",
            "reporting_date": self._reporting_date.isoformat(),
            "total_receivables": reserve["total_receivables"],
            "total_receivables_expression": reserve["total_receivables_expression"],
            "overdue_receivables": reserve["overdue_receivables"],
            "overdue_receivables_expression": reserve["overdue_receivables_expression"],
            "overdue_share_pct": reserve["overdue_share_pct"],
            "over_90_share_pct": reserve["over_90_share_pct"],
            "total_payables": payables["total"],
            "total_payables_expression": payables["expression"],
            "overdue_payables": overdue_payables["total"],
            "overdue_payables_expression": overdue_payables["expression"],
            "cash_51_balance": cash_51,
            "estimated_reserve": reserve["total_reserve"],
            "reserve_expression": reserve["reserve_expression"],
            "reserve_record_ids": reserve["reserve_record_ids"],
            "receivable_record_ids": reserve["all_record_ids"],
            "overdue_receivable_record_ids": reserve["overdue_record_ids"],
            "payable_record_ids": payables["record_ids"],
            "overdue_payable_record_ids": overdue_payables["record_ids"],
            "data_limitation": reserve["data_limitation"],
        }

    def get_overdue_registry(self, min_overdue_days: int = 1) -> dict[str, Any]:
        """Реестр просроченной ДЗ по стадиям регламента с неустойкой 0,1%/день (>=30 дн.).

        Сканирует полную выборку просроченных счетов (без усечения detail limit=50),
        чтобы `items`, `by_stage` и `total_estimated_penalty` всегда сходились с `total_overdue`.
        """
        rows = self._fetchall(
            """
            SELECT r.invoice, r.counterparty, r.amount_text, r.overdue_days, c.manager
            FROM receivables r
            LEFT JOIN counterparties c ON c.name = r.counterparty
            WHERE r.status = 'overdue' AND r.overdue_days >= ?
            ORDER BY r.amount_num DESC, r.invoice ASC
            LIMIT ?
            """,
            (int(min_overdue_days), self.MAX_SCAN_ROWS),
        )
        stage_defs = [
            ("Стадия 1 (1–15 дн.)", 1, 15),
            ("Стадия 2 (16–29 дн.)", 16, 29),
            ("Стадия 3 (30–60 дн.)", 30, 60),
            ("Стадия 4 (61–90 дн.)", 61, 90),
            ("Стадия 5 (> 90 дн.)", 91, 10_000),
        ]
        items: list[dict[str, Any]] = []
        overdue_amounts: list[Decimal] = []
        penalties: list[Decimal] = []
        stage_totals: dict[str, Decimal] = {name: Decimal("0.00") for name, _, _ in stage_defs}

        for r in rows:
            days = int(r["overdue_days"])
            amt = round_money(to_decimal(r["amount_text"]))
            overdue_amounts.append(amt)
            stage_name = "Стадия 5 (> 90 дн.)"
            for name, lo, hi in stage_defs:
                if lo <= days <= hi:
                    stage_name = name
                    break
            penalty = (
                round_money(amt * Decimal("0.001") * days)
                if days >= 30
                else Decimal("0.00")
            )
            if penalty > 0:
                penalties.append(penalty)
            stage_totals[stage_name] = round_money(stage_totals[stage_name] + amt)
            items.append(
                {
                    "invoice": r["invoice"],
                    "counterparty": r["counterparty"],
                    "manager": r["manager"],
                    "amount": amt,
                    "overdue_days": days,
                    "stage": stage_name,
                    "estimated_penalty_rub": penalty,
                }
            )

        return {
            "found": len(items) > 0,
            "reporting_date": self._reporting_date.isoformat(),
            "min_overdue_days": min_overdue_days,
            "count": len(items),
            "total_overdue": sum_money(overdue_amounts),
            "overdue_expression": build_sum_expression(overdue_amounts),
            "total_estimated_penalty": sum_money(penalties),
            "penalty_expression": build_sum_expression(penalties),
            "by_stage": {k: v for k, v in stage_totals.items() if v > 0},
            "items": items,
            "record_ids": [it["invoice"] for it in items],
            "file": "receivables.csv",
        }
