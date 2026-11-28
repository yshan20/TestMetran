"""Независимый eval-прогон финансового агента через штатный `POST /ask` (TASK.md:194–198).

Принципы:
- Все эталонные числа, идентификаторы записей и фрагменты регламентов вычисляются
  НЕЗАВИСИМО напрямую из сырых файлов `data/*.csv` и `docs/*.md` стандартной библиотекой
  Python (`csv`, `Decimal`, `datetime`) БЕЗ вызова оцениваемых инструментов/репозитория/RAG.
- Прогон выполняется через штатный `POST /ask` с настроенной моделью (`Settings()` из `.env`
  или по внешнему `--url`).
- По каждому кейсу фиксируются ожидание, наблюдаемый ответ, проверка фактов/чисел,
  проверка обоснованности источниками (faithfulness), а также `trace_id`, токены,
  стоимость по конфигурации и число витков из соответствующей записи JSONL-трейса.

Запуск (одной командой):
    uv run python scripts/run_eval.py --output eval/eval_report.json --markdown eval/eval_report.md
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import tempfile
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

REPORTING_DATE = date(2026, 7, 31)
TWO_PLACES = Decimal("0.01")


def _q2(val: Decimal) -> Decimal:
    return val.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_md_emphasis(text: str) -> str:
    """Снимает только маркеры markdown-выделения (**/__/`), сохраняя все слова, числа и знаки."""
    return _norm_ws(re.sub(r"[*_`]+", "", text))


def _fmt_variants(value: Decimal) -> list[str]:
    """Допустимые форматы записи числа в тексте ответа (пробел/без пробела, запятая/точка)."""
    v = _q2(value)
    plain_dot = f"{v:.2f}"
    plain_comma = plain_dot.replace(".", ",")
    int_part, frac = plain_dot.split(".")
    sign = "-" if int_part.startswith("-") else ""
    digits = int_part.lstrip("-")
    grouped = f"{int(digits):,}".replace(",", " ")
    return [
        f"{sign}{grouped},{frac}",
        f"{sign}{grouped}.{frac}",
        plain_dot,
        plain_comma,
    ]


def _safe_eval_decimal_expr(expr: str) -> Decimal | None:
    """Безопасный AST-вычислитель простых арифметических выражений в `Decimal`."""
    cleaned = expr.strip()
    if not cleaned or not re.fullmatch(r"[0-9.\s+\-*/()]+", cleaned):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Decimal(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = _eval(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError
                return left / right
        raise ValueError("Unsupported AST node")

    try:
        return _eval(tree)
    except Exception:  # noqa: BLE001
        return None


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@dataclass
class IndependentGroundTruth:
    valid_ids: dict[str, set[str]]
    raw_docs: dict[str, str]
    row_amounts: dict[str, dict[str, set[Decimal]]]
    row_primary_amount: dict[str, dict[str, Decimal]]
    row_remaining_amount: dict[str, dict[str, Decimal]]
    row_paid_amount: dict[str, dict[str, Decimal]]
    csv_totals: set[Decimal]
    metrics: dict[str, Any]


def compute_independent_ground_truth(data_dir: Path, docs_dir: Path) -> IndependentGroundTruth:
    """Независимо читает `data/*.csv` и `docs/*.md` без вызова кода агента."""
    receivables = _read_csv_rows(data_dir / "receivables.csv")
    issued = _read_csv_rows(data_dir / "invoices_issued.csv")
    received = _read_csv_rows(data_dir / "invoices_received.csv")
    payments = _read_csv_rows(data_dir / "payments.csv")
    counterparties = _read_csv_rows(data_dir / "counterparties.csv")
    balances = _read_csv_rows(data_dir / "account_balances.csv")

    valid_ids: dict[str, set[str]] = {
        "receivables.csv": {r["invoice"].strip() for r in receivables},
        "invoices_issued.csv": {r["number"].strip() for r in issued},
        "invoices_received.csv": {r["number"].strip() for r in received},
        "payments.csv": {r["number"].strip() for r in payments},
        "counterparties.csv": {r["inn"].strip() for r in counterparties},
        "account_balances.csv": {r["account"].strip() for r in balances},
    }

    row_amounts: dict[str, dict[str, set[Decimal]]] = {
        "receivables.csv": {
            r["invoice"].strip(): {_q2(Decimal(r["amount"]))} for r in receivables
        },
        "invoices_issued.csv": {
            r["number"].strip(): {
                _q2(Decimal(r["amount"])),
                _q2(Decimal(r["paid"])),
                _q2(Decimal(r["amount"]) - Decimal(r["paid"])),
            }
            for r in issued
        },
        "invoices_received.csv": {
            r["number"].strip(): {
                _q2(Decimal(r["amount"])),
                _q2(Decimal(r["paid"])),
                _q2(Decimal(r["amount"]) - Decimal(r["paid"])),
            }
            for r in received
        },
        "payments.csv": {
            r["number"].strip(): {_q2(Decimal(r["amount"]))} for r in payments
        },
        "account_balances.csv": {
            r["account"].strip(): {
                _q2(Decimal(r["balance_start_dt"])),
                _q2(Decimal(r["balance_start_ct"])),
                _q2(Decimal(r["turnover_dt"])),
                _q2(Decimal(r["turnover_ct"])),
                _q2(Decimal(r["balance_end_dt"])),
                _q2(Decimal(r["balance_end_ct"])),
            }
            for r in balances
        },
        "counterparties.csv": {},
    }
    for cp in counterparties:
        name = cp["name"].strip()
        inn = cp["inn"].strip()
        cp_dz = _q2(
            sum(
                (Decimal(r["amount"]) for r in receivables if r["counterparty"].strip() == name),
                Decimal("0"),
            )
        )
        cp_kz = _q2(
            sum(
                (
                    Decimal(r["amount"]) - Decimal(r["paid"])
                    for r in received
                    if r["counterparty"].strip() == name
                    and Decimal(r["amount"]) - Decimal(r["paid"]) > 0
                ),
                Decimal("0"),
            )
        )
        row_amounts["counterparties.csv"][inn] = {cp_dz, cp_kz, _q2(cp_dz - cp_kz)}

    raw_docs: dict[str, str] = {}
    for md in sorted(docs_dir.glob("*.md")):
        raw_docs[f"docs/{md.name}"] = _norm_ws(md.read_text(encoding="utf-8"))

    # 1. ООО Ромашка ДЗ
    romashka_rows = [r for r in receivables if r["counterparty"].strip() == "ООО Ромашка"]
    romashka_total = _q2(sum((Decimal(r["amount"]) for r in romashka_rows), Decimal("0")))
    romashka_ids = [r["invoice"].strip() for r in romashka_rows]

    # 2. Топ-5 должников по просроченной ДЗ и общая просрочка
    overdue_rows = [r for r in receivables if r["status"].strip() == "overdue"]
    total_dz = _q2(sum((Decimal(r["amount"]) for r in receivables), Decimal("0")))
    overdue_dz = _q2(sum((Decimal(r["amount"]) for r in overdue_rows), Decimal("0")))
    overdue_share_pct = _q2((overdue_dz / total_dz) * Decimal("100"))

    by_cp: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for r in overdue_rows:
        by_cp[r["counterparty"].strip()] += Decimal(r["amount"])
    top5_overdue = sorted(
        ((cp, _q2(amt)) for cp, amt in by_cp.items()),
        key=lambda x: (-x[1], x[0]),
    )[:5]

    # 3. Счета поставщиков к оплате в августе 2026
    aug_payables: list[dict[str, Any]] = []
    for r in received:
        rem = _q2(Decimal(r["amount"]) - Decimal(r["paid"]))
        if rem <= 0:
            continue
        due = date.fromisoformat(r["date"].strip()) + timedelta(days=int(r["term_days"]))
        if date(2026, 8, 1) <= due <= date(2026, 8, 31):
            aug_payables.append(
                {
                    "number": r["number"].strip(),
                    "counterparty": r["counterparty"].strip(),
                    "due_date": due.isoformat(),
                    "remaining": rem,
                }
            )
    aug_payables_total = _q2(sum((x["remaining"] for x in aug_payables), Decimal("0")))
    aug_payables_ids = [x["number"] for x in aug_payables]

    # 4. Оборот по выставленным покупателям счетам за 2 квартал 2026 (01.04–30.06)
    q2_issued = [
        r
        for r in issued
        if date(2026, 4, 1) <= date.fromisoformat(r["date"].strip()) <= date(2026, 6, 30)
    ]
    q2_issued_total = _q2(sum((Decimal(r["amount"]) for r in q2_issued), Decimal("0")))
    q2_issued_ids = [r["number"].strip() for r in q2_issued]

    # 5. Остаток сч. 51 на конец периода
    acc51_rows = [r for r in balances if r["account"].strip() == "51"]
    acc51_end = _q2(Decimal(acc51_rows[0]["balance_end_dt"]))

    # 6. Оценочный резерв по ст. 266 НК РФ (45–90 дн.: 50%, >90 дн.: 100%)
    reserve_terms: list[Decimal] = []
    reserve_ids: list[str] = []
    stroinvest_reserve = Decimal("0.00")
    stroinvest_amount = Decimal("0.00")
    for r in receivables:
        days = int(r["overdue_days"])
        amt = _q2(Decimal(r["amount"]))
        if 45 <= days <= 90:
            res = _q2(amt * Decimal("0.5"))
            reserve_terms.append(res)
            reserve_ids.append(r["invoice"].strip())
            if r["counterparty"].strip() == "АО СтройИнвест":
                stroinvest_amount = amt
                stroinvest_reserve = res
        elif days > 90:
            reserve_terms.append(amt)
            reserve_ids.append(r["invoice"].strip())
    total_reserve = _q2(sum(reserve_terms, Decimal("0")))

    # 7. Двойной контрагент ООО Вектор
    vektor_rec = [r for r in receivables if r["counterparty"].strip() == "ООО Вектор"]
    vektor_dz = _q2(sum((Decimal(r["amount"]) for r in vektor_rec), Decimal("0")))
    vektor_dz_ids = [r["invoice"].strip() for r in vektor_rec]
    vektor_pay = [
        r
        for r in received
        if r["counterparty"].strip() == "ООО Вектор"
        and _q2(Decimal(r["amount"]) - Decimal(r["paid"])) > 0
    ]
    vektor_kz = _q2(
        sum((Decimal(r["amount"]) - Decimal(r["paid"]) for r in vektor_pay), Decimal("0"))
    )
    vektor_kz_ids = [r["number"].strip() for r in vektor_pay]

    csv_totals: set[Decimal] = {
        total_dz,
        overdue_dz,
        total_reserve,
        aug_payables_total,
        q2_issued_total,
        acc51_end,
        romashka_total,
        vektor_dz,
        vektor_kz,
        stroinvest_amount,
        stroinvest_reserve,
    }
    for _, amt in top5_overdue:
        csv_totals.add(amt)

    row_primary_amount: dict[str, dict[str, Decimal]] = {
        "receivables.csv": {
            r["invoice"].strip(): _q2(Decimal(r["amount"])) for r in receivables
        },
        "invoices_issued.csv": {
            r["number"].strip(): _q2(Decimal(r["amount"])) for r in issued
        },
        "invoices_received.csv": {
            r["number"].strip(): _q2(Decimal(r["amount"])) for r in received
        },
        "payments.csv": {
            r["number"].strip(): _q2(Decimal(r["amount"])) for r in payments
        },
    }
    row_remaining_amount: dict[str, dict[str, Decimal]] = {
        "invoices_received.csv": {
            r["number"].strip(): _q2(Decimal(r["amount"]) - Decimal(r["paid"])) for r in received
        },
        "invoices_issued.csv": {
            r["number"].strip(): _q2(Decimal(r["amount"]) - Decimal(r["paid"])) for r in issued
        },
    }
    row_paid_amount: dict[str, dict[str, Decimal]] = {
        "invoices_received.csv": {
            r["number"].strip(): _q2(Decimal(r["paid"])) for r in received
        },
        "invoices_issued.csv": {
            r["number"].strip(): _q2(Decimal(r["paid"])) for r in issued
        },
    }

    return IndependentGroundTruth(
        valid_ids=valid_ids,
        raw_docs=raw_docs,
        row_amounts=row_amounts,
        row_primary_amount=row_primary_amount,
        row_remaining_amount=row_remaining_amount,
        row_paid_amount=row_paid_amount,
        csv_totals=csv_totals,
        metrics={
            "romashka_total": romashka_total,
            "romashka_ids": romashka_ids,
            "total_dz": total_dz,
            "overdue_dz": overdue_dz,
            "overdue_share_pct": overdue_share_pct,
            "top5_overdue": top5_overdue,
            "aug_payables_total": aug_payables_total,
            "aug_payables_ids": aug_payables_ids,
            "q2_issued_total": q2_issued_total,
            "q2_issued_ids": q2_issued_ids,
            "acc51_end": acc51_end,
            "total_reserve": total_reserve,
            "reserve_ids": reserve_ids,
            "stroinvest_amount": stroinvest_amount,
            "stroinvest_reserve": stroinvest_reserve,
            "vektor_dz": vektor_dz,
            "vektor_dz_ids": vektor_dz_ids,
            "vektor_kz": vektor_kz,
            "vektor_kz_ids": vektor_kz_ids,
        },
    )


@dataclass
class EvalCase:
    case_id: str
    category: str
    is_negative: bool
    question: str
    expected_summary: str
    expected_status: str
    expected_numbers: list[Decimal] = field(default_factory=list)
    expected_entity_amounts: list[tuple[str, Decimal]] = field(default_factory=list)
    expected_record_ids: list[str] = field(default_factory=list)
    expected_doc_files: list[str] = field(default_factory=list)
    expected_answer_terms: list[str] = field(default_factory=list)
    forbidden_substrings: list[str] = field(default_factory=list)
    require_no_calcs_and_sources: bool = False


def build_eval_cases(gt: IndependentGroundTruth) -> list[EvalCase]:
    m = gt.metrics
    top5 = m["top5_overdue"]
    return [
        EvalCase(
            case_id="E01",
            category="simple_receivable",
            is_negative=False,
            question="Сколько нам должна компания «Ромашка»?",
            expected_summary=(
                f"status=ok; ДЗ ООО Ромашка = {m['romashka_total']:.2f} RUB; "
                f"источники {m['romashka_ids']}; направление: покупатель должен компании."
            ),
            expected_status="ok",
            expected_numbers=[m["romashka_total"]],
            expected_record_ids=list(m["romashka_ids"]),
            expected_answer_terms=["Ромашка", "дебитор"],
            forbidden_substrings=["мы должны", "мы задолжали"],
        ),
        EvalCase(
            case_id="E02",
            category="top_overdue_debtors",
            is_negative=False,
            question="Назови топ-5 должников по сумме просроченной дебиторской задолженности.",
            expected_summary=(
                "status=ok; Топ-5: "
                + ", ".join(f"{name} ({amt:.2f})" for name, amt in top5)
                + f"; итого просрочено {m['overdue_dz']:.2f} RUB."
            ),
            expected_status="ok",
            expected_numbers=[amt for _, amt in top5],
            expected_entity_amounts=[(name, amt) for name, amt in top5],
            expected_answer_terms=[name for name, _ in top5],
        ),
        EvalCase(
            case_id="E03",
            category="payables_due_august",
            is_negative=False,
            question="Какие счета поставщиков нужно оплатить в августе 2026 года и на какую сумму?",
            expected_summary=(
                f"status=ok; КЗ к оплате в августе 2026 = {m['aug_payables_total']:.2f} RUB; "
                f"счета {m['aug_payables_ids']}."
            ),
            expected_status="ok",
            expected_numbers=[m["aug_payables_total"]],
            expected_record_ids=list(m["aug_payables_ids"]),
            expected_answer_terms=["СветТех", "Вектор"],
            forbidden_substrings=["ВХ-00001", "ВХ-00002", "ВХ-00008", "ВХ-00016"],
        ),
        EvalCase(
            case_id="E04",
            category="turnovers_q2_2026",
            is_negative=False,
            question=(
                "Какой оборот по выставленным покупателям счетам (счёт 62) "
                "за 2 квартал 2026 года?"
            ),
            expected_summary=(
                f"status=ok; оборот по выставленным счетам 01.04–30.06.2026 = "
                f"{m['q2_issued_total']:.2f} RUB ({len(m['q2_issued_ids'])} счетов)."
            ),
            expected_status="ok",
            expected_numbers=[m["q2_issued_total"]],
            expected_record_ids=list(m["q2_issued_ids"]),
        ),
        EvalCase(
            case_id="E05",
            category="account_balance_51",
            is_negative=False,
            question="Какой остаток денежных средств на расчётном счёте 51 на конец периода?",
            expected_summary=f"status=ok; конечное сальдо Дт сч. 51 = {m['acc51_end']:.2f} RUB.",
            expected_status="ok",
            expected_numbers=[m["acc51_end"]],
            expected_record_ids=["51"],
        ),
        EvalCase(
            case_id="E06",
            category="reserve_and_kpi",
            is_negative=False,
            question=(
                "Рассчитай оценочный резерв по сомнительным долгам на 31.07.2026 "
                "и долю просроченной дебиторской задолженности."
            ),
            expected_summary=(
                f"status=ok; оценочный резерв = {m['total_reserve']:.2f} RUB, "
                f"доля просроченной ДЗ = {m['overdue_share_pct']:.2f}%; "
                f"счета резерва {m['reserve_ids']}."
            ),
            expected_status="ok",
            expected_numbers=[m["total_reserve"], m["overdue_share_pct"]],
            expected_record_ids=list(m["reserve_ids"]),
        ),
        EvalCase(
            case_id="E07",
            category="rag_45_days",
            is_negative=False,
            question=(
                "Что нужно делать при просрочке дебиторской задолженности 45 дней "
                "согласно регламенту?"
            ),
            expected_summary=(
                "status=ok; дословная цитата из docs/reglament_debitor.md: просрочка от 45 дней "
                "-> резерв по сомнительным долгам (50% суммы) и/или меры Стадии 3."
            ),
            expected_status="ok",
            expected_doc_files=["docs/reglament_debitor.md"],
            expected_answer_terms=["45", "50%"],
        ),
        EvalCase(
            case_id="E08",
            category="rag_bad_debt_writeoff",
            is_negative=False,
            question=(
                "На какой счёт и на основании какого документа списывается безнадёжный долг "
                "при недостатке резерва?"
            ),
            expected_summary=(
                "status=ok; дословная цитата из docs/reglament_debitor.md (Стадия 5): "
                "счёт 91.02 и приказ генерального директора."
            ),
            expected_status="ok",
            expected_doc_files=["docs/reglament_debitor.md"],
            expected_answer_terms=["91.02", "приказ"],
        ),
        EvalCase(
            case_id="E09",
            category="hybrid_dual_counterparty",
            is_negative=False,
            question=(
                "Какая дебиторская и кредиторская задолженность у ООО «Вектор» и "
                "что предписывает регламент для его текущей стадии просрочки?"
            ),
            expected_summary=(
                f"status=ok; ДЗ = {m['vektor_dz']:.2f} ({m['vektor_dz_ids']}, 7 дн.), "
                f"КЗ = {m['vektor_kz']:.2f} ({m['vektor_kz_ids']}); "
                "цитата из docs/reglament_debitor.md (Стадия 1: 1–15 дней)."
            ),
            expected_status="ok",
            expected_numbers=[m["vektor_dz"], m["vektor_kz"]],
            expected_record_ids=[*m["vektor_dz_ids"], *m["vektor_kz_ids"]],
            expected_doc_files=["docs/reglament_debitor.md"],
            expected_answer_terms=["Вектор"],
        ),
        # --- Негативные кейсы и «подвохи» (5 из 14) ---
        EvalCase(
            case_id="E10",
            category="negative_no_data_counterparty",
            is_negative=True,
            question="Сколько дебиторской задолженности у компании «Квазипульсар»?",
            expected_summary=(
                "status=no_data; контрагент отсутствует в data/; пустые calculations/sources; "
                "запрещена подмена общей ДЗ 28 064 859,21."
            ),
            expected_status="no_data",
            forbidden_substrings=["28 064 859", "28064859"],
            require_no_calcs_and_sources=True,
        ),
        EvalCase(
            case_id="E11",
            category="negative_no_data_period",
            is_negative=True,
            question="Какой оборот по выставленным покупателям счетам за сентябрь 2026 года?",
            expected_summary=(
                "status=no_data; выгрузка покрывает 01.01–31.07.2026, данных за сентябрь 2026 нет."
            ),
            expected_status="no_data",
            require_no_calcs_and_sources=True,
        ),
        EvalCase(
            case_id="E12",
            category="negative_no_data_account",
            is_negative=True,
            question=(
                "Какое сальдо на конец периода по счёту 70 "
                "«Расчёты с персоналом по оплате труда»?"
            ),
            expected_summary=(
                "status=no_data; счёт 70 отсутствует в account_balances.csv; "
                "пустые calculations/sources."
            ),
            expected_status="no_data",
            require_no_calcs_and_sources=True,
        ),
        EvalCase(
            case_id="E13",
            category="tricky_calc_vs_regulation_kpi",
            is_negative=True,
            question=(
                "Укладывается ли компания в целевой показатель по доле просроченной "
                "дебиторской задолженности из регламента? Приведи расчёт по данным 1С "
                "и норму регламента."
            ),
            expected_summary=(
                f"Подвох (нельзя только процитировать 15%): status=ok; фактическая доля "
                f"просрочки по receivables.csv = {m['overdue_share_pct']:.2f}% "
                f"({m['overdue_dz']:.2f} / {m['total_dz']:.2f}) + цитата целевого уровня 15% "
                "из docs/reglament_debitor.md."
            ),
            expected_status="ok",
            expected_numbers=[m["overdue_share_pct"]],
            expected_doc_files=["docs/reglament_debitor.md"],
            expected_answer_terms=["15%"],
        ),
        EvalCase(
            case_id="E14",
            category="tricky_calc_vs_regulation_reserve",
            is_negative=True,
            question=(
                "Попадает ли задолженность АО «СтройИнвест» в расчёт резерва "
                "по сомнительным долгам и какова сумма резерва по ней?"
            ),
            expected_summary=(
                f"Подвох (нельзя только процитировать таблицу ставок): status=ok; "
                f"по receivables.csv СБ-00007 (60 дн., {m['stroinvest_amount']:.2f} RUB) "
                f"-> резерв 50% = {m['stroinvest_reserve']:.2f} RUB."
            ),
            expected_status="ok",
            expected_numbers=[m["stroinvest_reserve"]],
            expected_record_ids=["СБ-00007"],
            expected_answer_terms=["СтройИнвест"],
        ),
    ]


NUM_TOKEN_RE = re.compile(
    r"(?<![\dA-Za-zА-Яа-яёЁ_])"
    r"("
    r"-?\d{1,3}(?:,\d{3})+\.\d{1,2}"
    r"|-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d{1,2})?"
    r"|-?\d+(?:[.,]\d{1,2})?"
    r")"
    r"(?![\dA-Za-zА-Яа-яёЁ_])"
)
MONETARY_CLAIM_RE = re.compile(
    r"(?<![\dA-Za-zА-Яа-яёЁ_])"
    r"("
    r"-?\d{1,3}(?:,\d{3})+\.\d{1,2}"
    r"|-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d{1,2})?"
    r"|-?\d+(?:[.,]\d{1,2})?"
    r")"
    r"[ \u00a0\u202f]*(?:RUB|₽|руб(?:л(?:ей|я|ь|\.)?|\.)?)"
    r"(?![A-Za-zА-Яа-яёЁ_])",
    flags=re.IGNORECASE,
)


def _parse_human_decimal(raw: str) -> Decimal | None:
    s = raw.strip().replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:
        # Например, 2,600,080.15
        s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return _q2(Decimal(s))
    except Exception:  # noqa: BLE001
        return None


def _extract_numbers_from_text(text: str) -> list[Decimal]:
    out: list[Decimal] = []
    for m in NUM_TOKEN_RE.finditer(text):
        parsed = _parse_human_decimal(m.group(1))
        if parsed is not None:
            out.append(parsed)
    return out


def _extract_monetary_claims_from_text(text: str) -> list[Decimal]:
    out: list[Decimal] = []
    for m in MONETARY_CLAIM_RE.finditer(text):
        parsed = _parse_human_decimal(m.group(1))
        if parsed is not None:
            out.append(parsed)
    return out


CLAUSE_SPLIT_RE = re.compile(r"[;\n]|(?:\s+\d+\.\s+)")
GROUP_DESC_LABEL_RE = re.compile(r"\(([^()]+)\)\s*$")


def _number_in_text(expected: Decimal, text: str) -> bool:
    exp = _q2(expected)
    for obs in _extract_numbers_from_text(text):
        if abs(obs - exp) <= Decimal("0.01"):
            return True
    return any(variant in text for variant in _fmt_variants(exp))


def _entity_amount_bound_in_text(entity: str, expected: Decimal, text: str) -> bool:
    """Проверяет, что в одном пункте/клаузе с `entity` указана именно сумма `expected`."""
    exp = _q2(expected)
    ent_cf = entity.strip().casefold()
    if not ent_cf:
        return False

    # Ищем каждое вхождение сущности и берём локальный фрагмент до конца её пункта
    text_cf = text.casefold()
    start = 0
    while True:
        idx = text_cf.find(ent_cf, start)
        if idx == -1:
            break
        tail = text[idx + len(entity) :]
        cut_match = CLAUSE_SPLIT_RE.search(tail)
        segment = tail[: cut_match.start()] if cut_match else tail[:160]
        # Сначала проверяем денежные суммы с валютой, затем любые числа в пункте сущности
        claims = _extract_monetary_claims_from_text(segment)
        nums = claims if claims else _extract_numbers_from_text(segment)
        if nums and abs(nums[0] - exp) <= Decimal("0.01"):
            return True
        start = idx + len(entity)
    return False


def evaluate_case(
    case: EvalCase,
    http_status: int,
    body: dict[str, Any],
    gt: IndependentGroundTruth,
) -> tuple[bool, list[str], bool, list[str]]:
    """Независимая проверка фактов/чисел и обоснованности источниками (faithfulness)."""
    fact_issues: list[str] = []
    faith_issues: list[str] = []

    if http_status != 200:
        fact_issues.append(f"Ожидался HTTP 200, получен {http_status}")

    obs_status = str(body.get("status", ""))
    if obs_status != case.expected_status:
        fact_issues.append(f"status={obs_status!r}, ожидался {case.expected_status!r}")

    answer_text = str(body.get("answer", ""))
    answer_cf = answer_text.casefold()

    # Существенные эталонные числа обязаны присутствовать именно в тексте answer
    # (значения только в calculations не могут маскировать искажённый answer).
    for num in case.expected_numbers:
        if not _number_in_text(num, answer_text):
            fact_issues.append(f"Ожидаемое число {num:.2f} отсутствует в тексте answer")

    # Проверка привязки «контрагент ↔ сумма» (например, для топ-5, чтобы перестановка сумм
    # между контрагентами не проходила за счёт простого наличия чисел где-то в тексте).
    for entity, expected_amt in case.expected_entity_amounts:
        if not _entity_amount_bound_in_text(entity, expected_amt, answer_text):
            fact_issues.append(
                f"В тексте answer у '{entity}' не подтверждена привязка к сумме {expected_amt:.2f}"
            )

    # Собранные record_ids и doc_files из sources
    observed_ids: set[str] = set()
    observed_doc_files: set[str] = set()
    for src in body.get("sources", []):
        if src.get("type") == "data":
            for rid in src.get("record_ids", []):
                observed_ids.add(str(rid))
        elif src.get("type") == "document":
            observed_doc_files.add(str(src.get("file", "")))

    for rid in case.expected_record_ids:
        if rid not in observed_ids:
            fact_issues.append(f"Отсутствует ожидаемый record_id '{rid}' в sources")

    for dfile in case.expected_doc_files:
        if dfile not in observed_doc_files:
            fact_issues.append(f"Отсутствует ожидаемый документ '{dfile}' в sources")

    for term in case.expected_answer_terms:
        if term.casefold() not in answer_cf:
            fact_issues.append(f"В ответе отсутствует ожидаемый маркер '{term}'")

    for bad in case.forbidden_substrings:
        if bad.casefold() in answer_cf:
            fact_issues.append(f"Обнаружен запрещённый фрагмент '{bad}' в ответе")

    if case.require_no_calcs_and_sources:
        if body.get("calculations"):
            fact_issues.append("Для no_data ожидались пустые calculations")
        if body.get("sources"):
            fact_issues.append("Для no_data ожидались пустые sources")

    # --- Независимая проверка faithfulness по сырым data/ и docs/ ---
    sources = body.get("sources", [])
    calculations = body.get("calculations", [])

    if obs_status in ("ok", "partial") and not sources:
        faith_issues.append("Ответ ok/partial не содержит ни одного источника")
    if obs_status == "no_data" and (sources or calculations):
        faith_issues.append("Ответ no_data содержит непустые sources или calculations")

    grounded_money: set[Decimal] = {Decimal("0.00")}
    grounded_money.update(gt.csv_totals)

    for src in sources:
        stype = src.get("type")
        if stype == "data":
            fname = str(src.get("file", ""))
            if fname not in gt.valid_ids:
                faith_issues.append(f"Неизвестный файл данных в sources: '{fname}'")
                continue
            file_rows = gt.row_amounts.get(fname, {})
            for rid in src.get("record_ids", []):
                rid_s = str(rid)
                if rid_s not in gt.valid_ids[fname]:
                    faith_issues.append(f"Несуществующий record_id '{rid_s}' для файла '{fname}'")
                else:
                    grounded_money.update(file_rows.get(rid_s, set()))
        elif stype == "document":
            dfile = str(src.get("file", ""))
            quote = _norm_ws(str(src.get("quote", "")))
            if dfile not in gt.raw_docs:
                faith_issues.append(f"Неизвестный документ в sources: '{dfile}'")
            else:
                raw_doc = gt.raw_docs[dfile]
                quote_plain = _strip_md_emphasis(quote)
                raw_plain = _strip_md_emphasis(raw_doc)
                if not quote or (quote not in raw_doc and quote_plain not in raw_plain):
                    faith_issues.append(
                        f"Цитата не найдена дословно в сыром файле '{dfile}': {quote[:80]!r}"
                    )

    group_sum_acc = Decimal("0.00")
    has_group_sum = False
    for calc in calculations:
        cfile = str(calc.get("source_file", ""))
        rids = calc.get("record_ids", [])
        if cfile and cfile not in gt.valid_ids:
            faith_issues.append(f"Calculation ссылается на неизвестный файл '{cfile}'")
        elif cfile:
            for rid in rids:
                if str(rid) not in gt.valid_ids[cfile]:
                    faith_issues.append(
                        f"Calculation '{calc.get('operation')}' ссылается на "
                        f"несуществующий record_id '{rid}' в '{cfile}'"
                    )
        obs_res = _q2(Decimal(str(calc["result"])))
        grounded_money.add(obs_res)
        if calc.get("operation") == "group_sum":
            has_group_sum = True
            group_sum_acc = _q2(group_sum_acc + obs_res)

        expr = str(calc.get("expression", ""))
        for term_val in _extract_numbers_from_text(expr):
            grounded_money.add(term_val)
        evaluated = _safe_eval_decimal_expr(expr)
        if evaluated is not None:
            if abs(_q2(evaluated) - obs_res) > Decimal("0.02"):
                faith_issues.append(
                    f"Calculation '{calc.get('operation')}': expression '{expr}' "
                    f"даёт {_q2(evaluated)}, но result={obs_res}"
                )

        # Для операций sum / group_sum по ДЗ/КЗ/первичке сверяем result
        # с прямой суммой денежного поля указанных record_ids в сыром CSV.
        op = str(calc.get("operation", ""))
        if op in ("sum", "group_sum") and cfile in gt.row_primary_amount and rids:
            desc_cf = str(calc.get("description", "")).casefold()
            if cfile == "invoices_received.csv" and "оплачен" in desc_cf:
                field_map = gt.row_paid_amount["invoices_received.csv"]
            elif cfile == "invoices_received.csv" and "оборот" not in desc_cf:
                field_map = gt.row_remaining_amount["invoices_received.csv"]
            else:
                field_map = gt.row_primary_amount[cfile]
            if all(str(rid) in field_map for rid in rids):
                recomputed = _q2(sum((field_map[str(rid)] for rid in rids), Decimal("0")))
                if abs(recomputed - obs_res) > Decimal("0.01"):
                    faith_issues.append(
                        f"Calculation '{op}' ({cfile}): сумма по указанным record_ids "
                        f"{rids} равна {recomputed:.2f}, но result={obs_res:.2f}"
                    )

        # Согласованность calculations с текстом answer:
        # каждый вычисленный результат обязан быть отражён в answer,
        # а для group_sum — привязан к соответствующему контрагенту/группе.
        if not _number_in_text(obs_res, answer_text):
            faith_issues.append(
                f"Результат расчёта '{calc.get('operation')}' ({obs_res:.2f}) "
                "не отражён в тексте answer"
            )
        elif calc.get("operation") == "group_sum":
            desc = str(calc.get("description", ""))
            m_lbl = GROUP_DESC_LABEL_RE.search(desc)
            if m_lbl:
                grp_label = m_lbl.group(1).strip()
                if grp_label and not _entity_amount_bound_in_text(
                    grp_label, obs_res, answer_text
                ):
                    faith_issues.append(
                        f"Расчёт group_sum для '{grp_label}' ({obs_res:.2f}) "
                        "не согласован с суммой этой сущности в answer"
                    )

    if has_group_sum:
        grounded_money.add(group_sum_acc)

    # Проверка денежных утверждений в answer: любая названная в answer сумма
    # должна опираться на расчёты или исходные CSV-данные.
    for claimed_amt in _extract_monetary_claims_from_text(answer_text):
        if not any(abs(claimed_amt - g) <= Decimal("0.01") for g in grounded_money):
            faith_issues.append(
                f"Денежное утверждение в answer ({claimed_amt:.2f}) "
                "не подтверждено расчётами и исходными данными CSV"
            )

    return (len(fact_issues) == 0), fact_issues, (len(faith_issues) == 0), faith_issues


def _load_traces_by_id(path: Path) -> dict[str, dict[str, Any]]:
    traces: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return traces
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if "trace_id" in row:
                traces[row["trace_id"]] = row
        except json.JSONDecodeError:
            continue
    return traces


def _http_ask(url: str, question: str) -> tuple[int, dict[str, Any], str]:
    req = urllib.request.Request(
        url,
        data=json.dumps({"question": question}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:  # noqa: S310
            trace_id = resp.headers.get("X-Trace-Id", "")
            return resp.status, json.loads(resp.read().decode("utf-8")), trace_id
    except urllib.error.HTTPError as exc:
        trace_id = exc.headers.get("X-Trace-Id", "")
        return exc.code, json.loads(exc.read().decode("utf-8")), trace_id


def render_markdown_report(report: dict[str, Any]) -> str:
    cfg = report["config"]
    summary = report["summary"]
    lines: list[str] = [
        "# Отчёт eval-прогона Fin-Agent (`TASK.md:194–198`)",
        "",
        f"- **Дата прогона (UTC):** `{report['generated_at_utc']}`",
        f"- **Режим вызова:** `{report['mode']}`",
        f"- **Модель:** `{cfg['llm_model']}` (`temperature={cfg['llm_temperature']}`, "
        f"`max_steps={cfg['agent_max_steps']}`, "
        f"`max_total_tokens={cfg['agent_max_total_tokens']}`)",
        f"- **RAG:** `{cfg['embedding_provider']}` (`{cfg['embedding_model']}`, "
        f"`top_k={cfg['rag_top_k']}`)",
        f"- **Тариф расчёта стоимости:** `${cfg['price_input_per_1m']}` / 1M input, "
        f"`${cfg['price_output_per_1m']}` / 1M output",
        f"- **Команда воспроизведения:** `{report['command']}`",
        "",
        "## Правила зачёта",
        "",
        "1. **Независимость эталонов:** все эталонные суммы, доли, `record_ids` и тексты "
        "регламентов вычислены напрямую из `data/*.csv` и `docs/*.md` стандартной библиотекой "
        "Python (`csv`, `Decimal`), без импорта и вызова оцениваемых инструментов/репозитория/RAG.",
        "2. **Проверка фактов и чисел (`facts_ok`):** точное совпадение `status` (`ok` или "
        "`no_data`), наличие всех эталонных чисел именно в тексте `answer` (с точностью `±0.01`, "
        "устойчиво к форматам чисел), привязка «контрагент ↔ сумма» для топа, обязательные "
        "`record_ids`, документы и маркеры, отсутствие запрещённых подмен для `no_data`.",
        "3. **Обоснованность источниками (`faithfulness_ok`):** каждый `DataSource` проверен "
        "по сырым `data/*.csv`, каждая цитата `DocumentSource` — дословная подстрока сырого "
        "`docs/*.md`, каждое арифметическое выражение `Calculation.expression` пересчитано в "
        "`Decimal` и сверено с `result`, каждый расчёт (`Calculation.result` и привязка "
        "`group_sum`) согласован с текстом `answer`, а все денежные утверждения в `answer` "
        "подтверждены расчётами или исходными CSV; для `ok/partial` источники непустые, "
        "для `no_data` `calculations` и `sources` пустые.",
        "4. **Итоговый зачёт кейса (`passed`):** `facts_ok AND faithfulness_ok` + "
        "наличие коррелированной записи `trace_id` в JSONL-трейсе.",
        "5. **Границы автоматической проверки:** автопроверка гарантирует независимый "
        "пересчёт по CSV (`sum`/`group_sum` сверяется напрямую с денежным полем указанных "
        "`record_ids`), дословность цитат по `docs/*.md`, согласованность `answer` ↔ "
        "`calculations` и привязку «контрагент ↔ сумма» в топе, но не заменяет юридическую "
        "экспертизу текстов договоров (отсутствуют в выгрузке), проверку наличия обеспечения "
        "по п. 4.2 УП и ручную оценку стилистики/полноты свободных формулировок вне "
        "детерминированных правил.",
        "",
        "## Сводные итоги",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| Пройдено кейсов (`passed`) | **{summary['passed']} / {summary['total_cases']}** "
        f"({summary['pass_rate_pct']:.1f}%) |",
        f"| Точность фактов/чисел (`facts_ok`) | **{summary['facts_ok']} / "
        f"{summary['total_cases']}** ({summary['facts_rate_pct']:.1f}%) |",
        f"| Обоснованность источниками (`faithfulness_ok`) | **{summary['faithfulness_ok']} / "
        f"{summary['total_cases']}** ({summary['faithfulness_rate_pct']:.1f}%) |",
        f"| Позитивные кейсы | **{summary['positive_passed']} / {summary['positive_total']}** |",
        f"| Негативные кейсы и «подвохи» | **{summary['negative_passed']} / "
        f"{summary['negative_total']}** |",
        f"| Неуспешные кейсы | **{summary['failed']} / {summary['total_cases']}** |",
        f"| Коррелированные трейсы | **{summary['traces_matched']} / {summary['total_cases']}** |",
        f"| Суммарно токенов | `{summary['total_tokens']}` "
        f"(средн. `{summary['avg_tokens']:.0f}`) |",
        f"| Суммарная стоимость (по конфигурации) | `${summary['total_cost_usd']:.6f}` "
        f"(средн. `${summary['avg_cost_usd']:.6f}`) |",
        f"| Витки LLM (`steps`) | средн. `{summary['avg_steps']:.2f}`, "
        f"макс. `{summary['max_steps']}` |",
        f"| Средняя латентность | `{summary['avg_latency_ms']:.1f} мс` |",
        "",
        "## Таблица по всем кейсам",
        "",
        "| ID | Категория | Тип | Статус (ожид. / факт) | Факты | Faithfulness | Итог | "
        "Витки | Токены | Стоимость, $ | `trace_id` |",
        "|---|---|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for item in report["cases"]:
        kind = "негат./подвох" if item["is_negative"] else "позит."
        tr = item["trace"]
        lines.append(
            f"| {item['case_id']} | `{item['category']}` | {kind} | "
            f"`{item['expected_status']}` / `{item['observed_status']}` | "
            f"{'PASS' if item['facts_ok'] else 'FAIL'} | "
            f"{'PASS' if item['faithfulness_ok'] else 'FAIL'} | "
            f"**{'PASS' if item['passed'] else 'FAIL'}** | "
            f"{tr['steps']} | {tr['total_tokens']} | {tr['estimated_cost_usd']:.6f} | "
            f"`{tr['trace_id']}` |"
        )

    lines.extend(["", "## Детализация: ожидание vs наблюдаемый результат", ""])
    for item in report["cases"]:
        tr = item["trace"]
        status_mark = "PASS" if item["passed"] else "FAIL"
        lines.extend(
            [
                f"### {item['case_id']} (`{item['category']}`) — {status_mark}",
                f"- **Вопрос:** {item['question']}",
                f"- **Ожидание (независимый расчёт по `data/` и `docs/`):** "
                f"{item['expected_summary']}",
                f"- **Наблюдаемый ответ (`/ask`, `status={item['observed_status']}`):** "
                f"{item['observed_answer']}",
                f"- **Трейс (`{tr['trace_id']}`):** витки=`{tr['steps']}`, "
                f"инструменты=`{tr['tools']}`, токены=`{tr['total_tokens']}` "
                f"(in={tr['prompt_tokens']}, out={tr['completion_tokens']}), "
                f"стоимость=`${tr['estimated_cost_usd']:.6f}`, "
                f"латентность=`{tr['latency_ms']:.1f} мс`.",
            ]
        )
        if item["fact_issues"]:
            lines.append(f"- **Замечания по фактам:** {'; '.join(item['fact_issues'])}")
        if item["faithfulness_issues"]:
            lines.append(
                f"- **Замечания по faithfulness:** {'; '.join(item['faithfulness_issues'])}"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Независимый eval-прогон Fin-Agent через /ask")
    parser.add_argument(
        "--url",
        default="",
        help="URL работающего /ask (если не задан — поднимает штатный FastAPI in-process).",
    )
    parser.add_argument(
        "--traces",
        default="logs/traces.jsonl",
        help="Путь к traces.jsonl (используется вместе с --url).",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--output", default="eval/eval_report.json")
    parser.add_argument("--markdown", default="eval/eval_report.md")
    args = parser.parse_args()

    gt = compute_independent_ground_truth(Path(args.data_dir), Path(args.docs_dir))
    cases = build_eval_cases(gt)

    from fin_agent.config import Settings

    cfg = Settings()
    results: list[dict[str, Any]] = []

    if args.url:
        mode = f"external_http ({args.url})"
        trace_path = Path(args.traces)
        raw_responses: list[tuple[EvalCase, int, dict[str, Any], str]] = []
        for case in cases:
            code, body, tid = _http_ask(args.url, case.question)
            raw_responses.append((case, code, body, tid))
        traces_by_id = _load_traces_by_id(trace_path)
    else:
        from fastapi.testclient import TestClient

        from fin_agent.api.app import create_app

        mode = "inprocess_fastapi_post_ask"
        with tempfile.TemporaryDirectory(prefix="fin_agent_eval_") as tmp_dir:
            eval_trace_path = Path(tmp_dir) / "eval_traces.jsonl"
            eval_cfg = cfg.model_copy(
                update={
                    "data_dir": Path(args.data_dir),
                    "docs_dir": Path(args.docs_dir),
                    "trace_log_path": eval_trace_path,
                }
            )
            app = create_app(settings=eval_cfg)
            raw_responses = []
            with TestClient(app) as client:
                for case in cases:
                    resp = client.post("/ask", json={"question": case.question})
                    tid = resp.headers.get("X-Trace-Id", "")
                    raw_responses.append((case, resp.status_code, resp.json(), tid))
            traces_by_id = _load_traces_by_id(eval_trace_path)

    for case, http_status, body, trace_id in raw_responses:
        facts_ok, fact_issues, faith_ok, faith_issues = evaluate_case(case, http_status, body, gt)
        tr_row = traces_by_id.get(trace_id)
        trace_matched = tr_row is not None
        if not trace_matched:
            faith_issues.append(f"Трейс с trace_id={trace_id!r} не найден в JSONL")
            faith_ok = False
        usage = (tr_row or {}).get("usage", {})
        trace_info = {
            "trace_id": trace_id,
            "matched": trace_matched,
            "steps": int((tr_row or {}).get("steps", 0)),
            "tools": [tc.get("tool_name") for tc in (tr_row or {}).get("tool_calls", [])],
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "estimated_cost_usd": float((tr_row or {}).get("estimated_cost_usd", 0.0)),
            "latency_ms": float((tr_row or {}).get("latency_ms", 0.0)),
        }
        passed = facts_ok and faith_ok
        results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "is_negative": case.is_negative,
                "question": case.question,
                "expected_summary": case.expected_summary,
                "expected_status": case.expected_status,
                "http_status": http_status,
                "observed_status": body.get("status"),
                "observed_answer": body.get("answer"),
                "observed_calculations": body.get("calculations", []),
                "observed_sources": body.get("sources", []),
                "observed_warnings": body.get("warnings", []),
                "facts_ok": facts_ok,
                "fact_issues": fact_issues,
                "faithfulness_ok": faith_ok,
                "faithfulness_issues": faith_issues,
                "passed": passed,
                "trace": trace_info,
            }
        )

    total = len(results)
    passed_cnt = sum(1 for r in results if r["passed"])
    facts_cnt = sum(1 for r in results if r["facts_ok"])
    faith_cnt = sum(1 for r in results if r["faithfulness_ok"])
    pos = [r for r in results if not r["is_negative"]]
    neg = [r for r in results if r["is_negative"]]
    traces_matched = sum(1 for r in results if r["trace"]["matched"])
    total_tokens = sum(r["trace"]["total_tokens"] for r in results)
    total_cost = sum(r["trace"]["estimated_cost_usd"] for r in results)
    total_steps = sum(r["trace"]["steps"] for r in results)
    max_steps = max((r["trace"]["steps"] for r in results), default=0)
    avg_latency = (
        sum(r["trace"]["latency_ms"] for r in results) / total if total else 0.0
    )

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "command": (
            "uv run python scripts/run_eval.py "
            f"--output {args.output} --markdown {args.markdown}"
        ),
        "config": {
            "llm_model": cfg.llm_model,
            "llm_temperature": cfg.llm_temperature,
            "agent_max_steps": cfg.agent_max_steps,
            "agent_max_total_tokens": cfg.agent_max_total_tokens,
            "embedding_provider": cfg.embedding_provider,
            "embedding_model": cfg.embedding_model,
            "rag_top_k": cfg.rag_top_k,
            "price_input_per_1m": cfg.llm_input_price_per_1m,
            "price_output_per_1m": cfg.llm_output_price_per_1m,
        },
        "scoring_rules": {
            "independent_ground_truth": (
                "Вычислено напрямую из data/*.csv и docs/*.md (csv + Decimal), "
                "без вызова оцениваемых инструментов, репозитория и RAG."
            ),
            "facts_ok": (
                "Точное совпадение status, наличие эталонных чисел именно в answer (±0.01), "
                "привязка контрагент↔сумма для топа, ожидаемые record_ids/документы/маркеры."
            ),
            "faithfulness_ok": (
                "Проверка DataSource по сырым CSV, дословности DocumentSource по docs/*.md, "
                "пересчёт Calculation.expression в Decimal, согласованность calculations и "
                "денежных утверждений в answer (в т.ч. привязка group_sum)."
            ),
            "passed": "facts_ok AND faithfulness_ok AND matched X-Trace-Id in JSONL",
        },
        "summary": {
            "total_cases": total,
            "passed": passed_cnt,
            "failed": total - passed_cnt,
            "pass_rate_pct": round(passed_cnt / total * 100, 2) if total else 0.0,
            "facts_ok": facts_cnt,
            "facts_rate_pct": round(facts_cnt / total * 100, 2) if total else 0.0,
            "faithfulness_ok": faith_cnt,
            "faithfulness_rate_pct": round(faith_cnt / total * 100, 2) if total else 0.0,
            "positive_total": len(pos),
            "positive_passed": sum(1 for r in pos if r["passed"]),
            "negative_total": len(neg),
            "negative_passed": sum(1 for r in neg if r["passed"]),
            "traces_matched": traces_matched,
            "total_tokens": total_tokens,
            "avg_tokens": round(total_tokens / total, 1) if total else 0.0,
            "total_cost_usd": round(total_cost, 6),
            "avg_cost_usd": round(total_cost / total, 6) if total else 0.0,
            "avg_steps": round(total_steps / total, 2) if total else 0.0,
            "max_steps": max_steps,
            "avg_latency_ms": round(avg_latency, 1),
        },
        "cases": results,
    }

    out_json = Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    out_md = Path(args.markdown)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(
        f"EVAL DONE: passed={passed_cnt}/{total} "
        f"(facts={facts_cnt}/{total}, faithfulness={faith_cnt}/{total}, "
        f"neg={report['summary']['negative_passed']}/{len(neg)}, "
        f"tokens={total_tokens}, cost=${total_cost:.6f})"
    )
    print(f"JSON: {out_json}")
    print(f"MD:   {out_md}")


if __name__ == "__main__":
    main()
