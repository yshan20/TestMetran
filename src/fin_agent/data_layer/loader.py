"""Загрузка CSV-выгрузки 1С в in-memory SQLite и переключение в read-only режим."""

from __future__ import annotations

import csv
import re
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from fin_agent.data_layer.money import round_money, to_decimal

INVOICE_REF_RE = re.compile(r"(СБ-\d+|ВХ-\d+)")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Не найден обязательный файл данных: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_csvs_into_sqlite(data_dir: Path, reporting_date: date) -> sqlite3.Connection:
    """Создаёт in-memory SQLite БД из `data/*.csv` и включает `PRAGMA query_only = ON`."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row

    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE counterparties (
            name TEXT PRIMARY KEY,
            inn TEXT NOT NULL,
            type TEXT NOT NULL,
            region TEXT NOT NULL,
            manager TEXT NOT NULL
        );

        CREATE TABLE invoices_issued (
            number TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            counterparty TEXT NOT NULL,
            amount_text TEXT NOT NULL,
            amount_num REAL NOT NULL,
            term_days INTEGER NOT NULL,
            due_date TEXT NOT NULL,
            status TEXT NOT NULL,
            paid_text TEXT NOT NULL,
            paid_num REAL NOT NULL,
            remaining_text TEXT NOT NULL,
            remaining_num REAL NOT NULL
        );

        CREATE TABLE invoices_received (
            number TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            counterparty TEXT NOT NULL,
            amount_text TEXT NOT NULL,
            amount_num REAL NOT NULL,
            term_days INTEGER NOT NULL,
            due_date TEXT NOT NULL,
            status TEXT NOT NULL,
            paid_text TEXT NOT NULL,
            paid_num REAL NOT NULL,
            remaining_text TEXT NOT NULL,
            remaining_num REAL NOT NULL,
            overdue_days INTEGER NOT NULL
        );

        CREATE TABLE payments (
            number TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            counterparty TEXT NOT NULL,
            amount_text TEXT NOT NULL,
            amount_num REAL NOT NULL,
            purpose TEXT NOT NULL,
            invoice_number TEXT,
            direction TEXT NOT NULL
        );

        CREATE TABLE account_balances (
            account TEXT PRIMARY KEY,
            balance_start_dt TEXT NOT NULL,
            balance_start_ct TEXT NOT NULL,
            turnover_dt TEXT NOT NULL,
            turnover_ct TEXT NOT NULL,
            balance_end_dt TEXT NOT NULL,
            balance_end_ct TEXT NOT NULL
        );

        CREATE TABLE receivables (
            invoice TEXT PRIMARY KEY,
            counterparty TEXT NOT NULL,
            contract TEXT NOT NULL,
            amount_text TEXT NOT NULL,
            amount_num REAL NOT NULL,
            invoice_date TEXT NOT NULL,
            overdue_days INTEGER NOT NULL,
            status TEXT NOT NULL
        );
        """
    )

    for row in _read_csv(data_dir / "counterparties.csv"):
        cur.execute(
            "INSERT INTO counterparties (name, inn, type, region, manager) VALUES (?, ?, ?, ?, ?)",
            (row["name"], row["inn"], row["type"], row["region"], row["manager"]),
        )

    for row in _read_csv(data_dir / "invoices_issued.csv"):
        inv_date = date.fromisoformat(row["date"])
        term = int(row["term_days"])
        due = inv_date + timedelta(days=term)
        amount = round_money(to_decimal(row["amount"]))
        paid = round_money(to_decimal(row["paid"]))
        remaining = round_money(amount - paid)
        cur.execute(
            """
            INSERT INTO invoices_issued (
                number, date, counterparty, amount_text, amount_num, term_days,
                due_date, status, paid_text, paid_num, remaining_text, remaining_num
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["number"],
                row["date"],
                row["counterparty"],
                f"{amount:.2f}",
                float(amount),
                term,
                due.isoformat(),
                row["status"],
                f"{paid:.2f}",
                float(paid),
                f"{remaining:.2f}",
                float(remaining),
            ),
        )

    for row in _read_csv(data_dir / "invoices_received.csv"):
        inv_date = date.fromisoformat(row["date"])
        term = int(row["term_days"])
        due = inv_date + timedelta(days=term)
        amount = round_money(to_decimal(row["amount"]))
        paid = round_money(to_decimal(row["paid"]))
        remaining = round_money(amount - paid)
        overdue_days = max(0, (reporting_date - due).days) if remaining > 0 else 0
        cur.execute(
            """
            INSERT INTO invoices_received (
                number, date, counterparty, amount_text, amount_num, term_days,
                due_date, status, paid_text, paid_num, remaining_text, remaining_num, overdue_days
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["number"],
                row["date"],
                row["counterparty"],
                f"{amount:.2f}",
                float(amount),
                term,
                due.isoformat(),
                row["status"],
                f"{paid:.2f}",
                float(paid),
                f"{remaining:.2f}",
                float(remaining),
                overdue_days,
            ),
        )

    for row in _read_csv(data_dir / "payments.csv"):
        amount = round_money(to_decimal(row["amount"]))
        match = INVOICE_REF_RE.search(row["purpose"])
        invoice_ref = match.group(1) if match else None
        if invoice_ref and invoice_ref.startswith("СБ-"):
            direction = "incoming"
        elif invoice_ref and invoice_ref.startswith("ВХ-"):
            direction = "outgoing"
        else:
            direction = "other"
        cur.execute(
            """
            INSERT INTO payments (
                number, date, counterparty, amount_text, amount_num,
                purpose, invoice_number, direction
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["number"],
                row["date"],
                row["counterparty"],
                f"{amount:.2f}",
                float(amount),
                row["purpose"],
                invoice_ref,
                direction,
            ),
        )

    for row in _read_csv(data_dir / "account_balances.csv"):
        cur.execute(
            """
            INSERT INTO account_balances (
                account, balance_start_dt, balance_start_ct,
                turnover_dt, turnover_ct, balance_end_dt, balance_end_ct
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["account"],
                row["balance_start_dt"],
                row["balance_start_ct"],
                row["turnover_dt"],
                row["turnover_ct"],
                row["balance_end_dt"],
                row["balance_end_ct"],
            ),
        )

    for row in _read_csv(data_dir / "receivables.csv"):
        amount = round_money(to_decimal(row["amount"]))
        cur.execute(
            """
            INSERT INTO receivables (
                invoice, counterparty, contract, amount_text, amount_num,
                invoice_date, overdue_days, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["invoice"],
                row["counterparty"],
                row["contract"],
                f"{amount:.2f}",
                float(amount),
                row["invoice_date"],
                int(row["overdue_days"]),
                row["status"],
            ),
        )

    conn.commit()
    # Блокируем любые операции записи в БД на уровне SQLite
    conn.execute("PRAGMA query_only = ON;")
    return conn
