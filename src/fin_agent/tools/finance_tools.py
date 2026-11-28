"""Типизированные расчётные инструменты поверх read-only `FinanceRepositoryProtocol`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fin_agent.data_layer.repository import validate_date_range, validate_iso_date
from fin_agent.interfaces import FinanceRepositoryProtocol, ToolExecutionResult
from fin_agent.schemas import Calculation, DataSource
from fin_agent.tools.base import BaseTool

# --- 1. Дебиторская задолженность (receivables.csv) ---


class ReceivablesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    counterparty: str | None = Field(default=None, description="Покупатель (имя или ИНН)")
    status: Literal["current", "overdue"] | None = Field(default=None)
    min_overdue_days: int | None = Field(default=None, ge=0)
    max_overdue_days: int | None = Field(default=None, ge=0)
    manager: str | None = Field(default=None, description="Менеджер")
    region: str | None = Field(default=None, description="Регион")
    group_by: Literal["counterparty", "manager", "region", "status"] | None = Field(default=None)
    top_n: int | None = Field(default=None, ge=1, le=50)
    limit: int = Field(default=50, ge=1, le=100, description="Лимит строк детализации")


class QueryReceivablesTool(BaseTool):
    name = "query_receivables"
    description = (
        "Дебиторская задолженность покупателей (receivables.csv) на 31.07.2026: "
        "суммы, просрочка, топ-N, срезы по контрагенту/менеджеру/региону."
    )
    args_schema = ReceivablesArgs

    def __init__(self, repo: FinanceRepositoryProtocol) -> None:
        self._repo = repo

    def execute(self, args: ReceivablesArgs) -> ToolExecutionResult:
        res = self._repo.query_receivables(
            counterparty=args.counterparty,
            status=args.status,
            min_overdue_days=args.min_overdue_days,
            max_overdue_days=args.max_overdue_days,
            manager=args.manager,
            region=args.region,
            group_by=args.group_by,
            top_n=args.top_n,
            limit=args.limit,
        )
        subj = (args.counterparty or "").strip() or None
        if res.get("ambiguous"):
            cand_inns = [str(x) for x in res.get("candidate_inns", []) if x]
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=True,
                payload=res,
                calculations=[],
                sources=(
                    [DataSource(file="counterparties.csv", record_ids=cand_inns)]
                    if cand_inns
                    else []
                ),
                warnings=[res["message"]],
                subject_query=subj,
            )
        if not res["found"]:
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=False,
                payload=res,
                warnings=[res["message"]],
                subject_query=subj,
            )

        calcs: list[Calculation] = []
        if res["grouped"] is not None:
            label_key = args.group_by or "group"
            for grp in res["grouped"]:
                calcs.append(
                    Calculation(
                        operation="group_sum",
                        expression=grp["expression"],
                        result=grp["total"],
                        currency="RUB",
                        description=f"ДЗ ({grp[label_key]})",
                        source_file=res["file"],
                        record_ids=list(grp["record_ids"]),
                    )
                )
        else:
            calcs.append(
                Calculation(
                    operation="sum",
                    expression=res["expression"],
                    result=res["total"],
                    currency="RUB",
                    description="Сумма дебиторской задолженности",
                    source_file=res["file"],
                    record_ids=list(res["record_ids"]),
                )
            )

        sources = (
            [DataSource(file=res["file"], record_ids=list(res["record_ids"]))]
            if res["record_ids"]
            else []
        )
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=res["count"] > 0 or bool(res["matched_counterparties"]),
            payload=res,
            calculations=calcs,
            sources=sources,
            subject_query=subj,
        )


# --- 2. Кредиторская задолженность / счета поставщиков (invoices_received.csv) ---


class PayablesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    counterparty: str | None = Field(default=None, description="Поставщик (имя или ИНН)")
    status: Literal["pending", "overdue", "paid"] | None = Field(default=None)
    due_from: str | None = Field(default=None, description="Срок оплаты с YYYY-MM-DD")
    due_to: str | None = Field(default=None, description="Срок оплаты по YYYY-MM-DD")
    date_from: str | None = Field(default=None, description="Дата счёта с YYYY-MM-DD")
    date_to: str | None = Field(default=None, description="Дата счёта по YYYY-MM-DD")
    group_by: Literal["counterparty", "status"] | None = Field(default=None)
    top_n: int | None = Field(default=None, ge=1, le=50)
    limit: int = Field(default=50, ge=1, le=100, description="Лимит строк детализации")

    @field_validator("due_from", "due_to", "date_from", "date_to")
    @classmethod
    def check_iso_dates(cls, value: str | None, info: object) -> str | None:
        field_name = getattr(info, "field_name", "date")
        return validate_iso_date(value, field_name)

    @model_validator(mode="after")
    def check_ranges(self) -> PayablesArgs:
        validate_date_range(self.due_from, self.due_to, "due_from", "due_to")
        validate_date_range(self.date_from, self.date_to, "date_from", "date_to")
        return self


class QueryPayablesTool(BaseTool):
    name = "query_payables"
    description = (
        "Кредиторская задолженность поставщикам (invoices_received.csv) с вычисленным due_date "
        "и остатком к оплате."
    )
    args_schema = PayablesArgs

    def __init__(self, repo: FinanceRepositoryProtocol) -> None:
        self._repo = repo

    def execute(self, args: PayablesArgs) -> ToolExecutionResult:
        res = self._repo.query_payables(
            counterparty=args.counterparty,
            status=args.status,
            due_from=args.due_from,
            due_to=args.due_to,
            date_from=args.date_from,
            date_to=args.date_to,
            group_by=args.group_by,
            top_n=args.top_n,
            limit=args.limit,
        )
        subj = (args.counterparty or "").strip() or None
        if res.get("ambiguous"):
            cand_inns = [str(x) for x in res.get("candidate_inns", []) if x]
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=True,
                payload=res,
                calculations=[],
                sources=(
                    [DataSource(file="counterparties.csv", record_ids=cand_inns)]
                    if cand_inns
                    else []
                ),
                warnings=[res["message"]],
                subject_query=subj,
            )
        if not res["found"]:
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=False,
                payload=res,
                warnings=[res["message"]],
                subject_query=subj,
            )

        calcs: list[Calculation] = []
        is_paid = res.get("amount_field") == "paid"
        if res["grouped"] is not None:
            label_key = args.group_by or "group"
            for grp in res["grouped"]:
                calcs.append(
                    Calculation(
                        operation="group_sum",
                        expression=grp["expression"],
                        result=grp["total"],
                        currency="RUB",
                        description=(
                            f"Оплачено поставщику ({grp[label_key]})"
                            if is_paid
                            else f"КЗ поставщику ({grp[label_key]})"
                        ),
                        source_file=res["file"],
                        record_ids=list(grp["record_ids"]),
                    )
                )
        else:
            calcs.append(
                Calculation(
                    operation="sum",
                    expression=res["expression"],
                    result=res["total"],
                    currency="RUB",
                    description=(
                        "Сумма оплаченных счетов поставщикам"
                        if is_paid
                        else "Сумма задолженности поставщикам"
                    ),
                    source_file=res["file"],
                    record_ids=list(res["record_ids"]),
                )
            )

        sources = (
            [DataSource(file=res["file"], record_ids=list(res["record_ids"]))]
            if res["record_ids"]
            else []
        )
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=res["count"] > 0 or bool(res["matched_counterparties"]),
            payload=res,
            calculations=calcs,
            sources=sources,
            subject_query=subj,
        )


# --- 3. Обороты и первичка за период ---


class TurnoversArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flow: Literal["62_dt_issued", "62_ct_payments", "60_ct_received", "60_dt_payments"] = Field(
        ...,
        description="62_dt_issued, 62_ct_payments, 60_ct_received или 60_dt_payments",
    )
    date_from: str | None = Field(default=None, description="YYYY-MM-DD")
    date_to: str | None = Field(default=None, description="YYYY-MM-DD")
    counterparty: str | None = Field(default=None)
    status: Literal["paid", "pending", "overdue"] | None = Field(default=None)
    limit: int = Field(default=50, ge=1, le=100)

    @field_validator("date_from", "date_to")
    @classmethod
    def check_iso_dates(cls, value: str | None, info: object) -> str | None:
        field_name = getattr(info, "field_name", "date")
        return validate_iso_date(value, field_name)

    @model_validator(mode="after")
    def check_ranges(self) -> TurnoversArgs:
        validate_date_range(self.date_from, self.date_to, "date_from", "date_to")
        return self


class QueryTurnoversTool(BaseTool):
    name = "query_turnovers"
    description = (
        "Обороты за период (месяц/квартал Q1/Q2 2026) по первичке: "
        "62_dt_issued, 62_ct_payments, 60_ct_received, 60_dt_payments."
    )
    args_schema = TurnoversArgs

    def __init__(self, repo: FinanceRepositoryProtocol) -> None:
        self._repo = repo

    def execute(self, args: TurnoversArgs) -> ToolExecutionResult:
        res = self._repo.query_turnovers(
            flow=args.flow,
            date_from=args.date_from,
            date_to=args.date_to,
            counterparty=args.counterparty,
            status=args.status,
            limit=args.limit,
        )
        subj = (args.counterparty or "").strip() or None
        if res.get("ambiguous"):
            cand_inns = [str(x) for x in res.get("candidate_inns", []) if x]
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=True,
                payload=res,
                calculations=[],
                sources=(
                    [DataSource(file="counterparties.csv", record_ids=cand_inns)]
                    if cand_inns
                    else []
                ),
                warnings=[res["message"]],
                subject_query=subj,
            )
        if not res["found"]:
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=False,
                payload=res,
                warnings=[res.get("message", "Данные не найдены.")],
                subject_query=subj,
            )

        calcs = [
            Calculation(
                operation="sum",
                expression=res["expression"],
                result=res["total"],
                currency="RUB",
                description=f"Оборот ({args.flow})",
                source_file=res["file"],
                record_ids=list(res["record_ids"]),
            )
        ]
        sources = (
            [DataSource(file=res["file"], record_ids=list(res["record_ids"]))]
            if res["record_ids"]
            else []
        )
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=res["count"] > 0,
            payload=res,
            calculations=calcs,
            sources=sources,
            subject_query=subj,
        )


# --- 4. ОСВ по счетам (account_balances.csv) ---


class AccountBalancesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account: str | None = Field(default=None, description="Счёт: 51, 50, 60.01, 62.01, 68.02 и др.")


class GetAccountBalancesTool(BaseTool):
    name = "get_account_balances"
    description = (
        "ОСВ (account_balances.csv) за весь период 01.01–31.07.2026 без разбивки по месяцам."
    )
    args_schema = AccountBalancesArgs

    def __init__(self, repo: FinanceRepositoryProtocol) -> None:
        self._repo = repo

    def execute(self, args: AccountBalancesArgs) -> ToolExecutionResult:
        res = self._repo.get_account_balances(account=args.account)
        acc_clean = (args.account or "").strip()
        subj = f"счёт {acc_clean}" if acc_clean else None
        warnings: list[str] = []
        if not res["found"] and acc_clean:
            warnings.append(
                f"Счёт '{acc_clean}' отсутствует в выгрузке ОСВ (account_balances.csv)."
            )
        sources = (
            [DataSource(file=res["file"], record_ids=list(res["record_ids"]))]
            if res["record_ids"]
            else []
        )
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=res["found"],
            payload=res,
            sources=sources,
            warnings=warnings,
            subject_query=subj,
        )


# --- 5. Справочник контрагентов (counterparties.csv) ---


class CounterpartyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(default=None, description="Имя или ИНН")
    cp_type: Literal["buyer", "supplier", "both"] | None = Field(default=None)
    region: str | None = Field(default=None)
    manager: str | None = Field(default=None)
    limit: int = Field(default=50, ge=1, le=100)


class LookupCounterpartyTool(BaseTool):
    name = "lookup_counterparty"
    description = "Справочник контрагентов (counterparties.csv): ИНН, тип, регион, менеджер, ДЗ/КЗ."
    args_schema = CounterpartyArgs

    def __init__(self, repo: FinanceRepositoryProtocol) -> None:
        self._repo = repo

    def execute(self, args: CounterpartyArgs) -> ToolExecutionResult:
        res = self._repo.lookup_counterparty(
            query=args.query,
            cp_type=args.cp_type,
            region=args.region,
            manager=args.manager,
            limit=args.limit,
        )
        subj = args.query.strip() if args.query and args.query.strip() else None
        sources = (
            [DataSource(file=res["file"], record_ids=list(res["record_ids"]))]
            if res["record_ids"]
            else []
        )
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=res["found"],
            payload=res,
            sources=sources,
            subject_query=subj,
        )


# --- 6. Оценочный расчёт резерва по сомнительным долгам и KPI дебиторки ---


class ReserveArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CalculateReserveAndKPIsTool(BaseTool):
    name = "calculate_reserve_and_kpis"
    description = (
        "Оценочный расчёт резерва по сомнительным долгам на 31.07.2026 (45–90д 50%, >90д 100%, "
        "без данных об обеспечении п. 4.2 УП) и KPI дебиторки."
    )
    args_schema = ReserveArgs

    def __init__(self, repo: FinanceRepositoryProtocol) -> None:
        self._repo = repo

    def execute(self, args: ReserveArgs) -> ToolExecutionResult:
        res = self._repo.calculate_reserve_and_kpis()
        overdue_expr = (
            f"{res['overdue_receivables']:.2f} / {res['total_receivables']:.2f} * 100"
        )
        over90_expr = (
            f"{res['over_90_days_receivables']:.2f} / {res['total_receivables']:.2f} * 100"
        )
        calcs = [
            Calculation(
                operation="doubtful_debt_reserve",
                expression=res["reserve_expression"],
                result=res["total_reserve"],
                currency="RUB",
                description=(
                    "Оценочный резерв по сомнительным долгам на 31.07.2026 "
                    "(в допущении отсутствия обеспечения по п. 4.2 УП)"
                ),
                source_file=res["file"],
                record_ids=list(res["reserve_record_ids"]),
            ),
            Calculation(
                operation="ratio",
                expression=overdue_expr,
                result=res["overdue_share_pct"],
                currency=None,
                unit="%",
                description="Доля просроченной ДЗ",
                source_file=res["file"],
                record_ids=list(res["all_record_ids"]),
            ),
            Calculation(
                operation="ratio",
                expression=over90_expr,
                result=res["over_90_share_pct"],
                currency=None,
                unit="%",
                description="Доля ДЗ с просрочкой более 90 дней",
                source_file=res["file"],
                record_ids=list(res["all_record_ids"]),
            ),
        ]
        sources = [DataSource(file=res["file"], record_ids=list(res["all_record_ids"]))]
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=True,
            payload=res,
            calculations=calcs,
            sources=sources,
            warnings=[res["data_limitation"]],
        )


def build_finance_tools(repo: FinanceRepositoryProtocol) -> list[BaseTool]:
    return [
        QueryReceivablesTool(repo),
        QueryPayablesTool(repo),
        QueryTurnoversTool(repo),
        GetAccountBalancesTool(repo),
        LookupCounterpartyTool(repo),
        CalculateReserveAndKPIsTool(repo),
    ]
