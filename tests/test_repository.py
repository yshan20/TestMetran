"""Автотесты слоя данных: эталонные расчёты (Decimal), граничные случаи и read-only SQLite."""

from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from fin_agent.data_layer.loader import load_csvs_into_sqlite
from fin_agent.data_layer.repository import SqliteFinanceRepository

DATA_DIR = Path("data")
REPORTING_DATE = date(2026, 7, 31)


@pytest.fixture()
def repo() -> SqliteFinanceRepository:
    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    return SqliteFinanceRepository(conn, REPORTING_DATE)


def test_sqlite_is_strictly_read_only() -> None:
    conn = load_csvs_into_sqlite(DATA_DIR, REPORTING_DATE)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM receivables")


def test_romashka_receivables_exact_decimal(repo: SqliteFinanceRepository) -> None:
    res = repo.query_receivables(counterparty="«Ромашка»")
    assert res["found"] is True
    assert res["total"] == Decimal("2600080.15")
    assert set(res["record_ids"]) == {"СБ-00026", "СБ-00010"}


def test_total_overdue_receivables(repo: SqliteFinanceRepository) -> None:
    res = repo.query_receivables(status="overdue")
    assert res["found"] is True
    assert res["count"] == 10
    assert res["total"] == Decimal("22910843.14")


def test_top_5_overdue_debtors(repo: SqliteFinanceRepository) -> None:
    res = repo.query_receivables(status="overdue", group_by="counterparty", top_n=5)
    assert res["found"] is True
    grouped = res["grouped"]
    assert len(grouped) == 5
    assert grouped[0]["counterparty"] == "ООО ПродТорг"
    assert grouped[0]["total"] == Decimal("5605469.33")
    assert [g["counterparty"] for g in grouped] == [
        "ООО ПродТорг",
        "ООО ТоргСервис",
        "ИП Смирнов А.А.",
        "АО СтройИнвест",
        "ООО ДорСервис",
    ]


def test_q2_2026_account_62_dt_turnover(repo: SqliteFinanceRepository) -> None:
    res = repo.query_turnovers(
        flow="62_dt_issued",
        date_from="2026-04-01",
        date_to="2026-06-30",
    )
    assert res["found"] is True
    assert res["count"] == 11
    assert res["total"] == Decimal("21397501.10")


def test_payables_due_in_august_2026(repo: SqliteFinanceRepository) -> None:
    res = repo.query_payables(due_from="2026-08-01", due_to="2026-08-31")
    assert res["found"] is True
    assert res["total"] == Decimal("3514117.81")
    assert set(res["record_ids"]) == {"ВХ-00005", "ВХ-00012"}


def test_reserve_and_kpis_calculation(repo: SqliteFinanceRepository) -> None:
    res = repo.calculate_reserve_and_kpis()
    # 50% от СБ-00007 (2678147.57 * 0.5 = 1339073.79 ROUND_HALF_UP) + 100% (>90д: 7348299.24)
    assert res["total_reserve"] == Decimal("8687373.03")
    assert res["overdue_share_pct"] == Decimal("81.64")
    assert res["over_90_share_pct"] == Decimal("26.18")


def test_unknown_counterparty_vs_zero_activity_counterparty(
    repo: SqliteFinanceRepository,
) -> None:
    missing = repo.query_receivables(counterparty="ООО НесуществующаяКомпания")
    assert missing["found"] is False

    zero_debt = repo.query_receivables(counterparty="СтройМастер")
    assert zero_debt["found"] is True
    assert zero_debt["total"] == Decimal("0.00")
