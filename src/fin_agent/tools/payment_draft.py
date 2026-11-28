"""Human-in-the-loop инструмент подготовки черновика платежа (`draft_payment`, строго dry-run).

Архитектурная гарантия безопасности:
- LLM передаёт только указатель счёта поставщика (`invoice_number`) и опциональную сумму/дату;
- все реквизиты (получатель, ИНН, назначение, остаток к оплате, сч. 51)
  подставляются на сервере из read-only SQLite (`invoices_received` + `counterparties`);
- `dry_run` зафиксирован в `Literal[True]`, проведение и запись в `data/` невозможны по конструкции;
- черновик хранится только в памяти со статусом `pending_human_approval`.
"""

from __future__ import annotations

import hashlib
import re
import threading
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from fin_agent.data_layer.money import round_money
from fin_agent.data_layer.repository import SqliteFinanceRepository
from fin_agent.interfaces import ToolExecutionResult
from fin_agent.schemas import Calculation, DataSource
from fin_agent.tools.base import BaseTool

SUPPLIER_INVOICE_RE = re.compile(r"^ВХ-\d{5}$")
INN_RE = re.compile(r"^\d{10}$|^\d{12}$")


class DraftPaymentArgs(BaseModel):
    """Схема входных аргументов от LLM: реквизиты получателя и ИНН намеренно запрещены."""

    model_config = ConfigDict(extra="forbid")

    invoice_number: str = Field(
        ...,
        description="Номер счёта поставщика формата ВХ-XXXXX из invoices_received.csv",
    )
    amount: Decimal | None = Field(
        default=None,
        gt=Decimal("0"),
        description="Сумма платежа в RUB (не больше остатка; если не указана — полный остаток)",
    )
    payment_date: str | None = Field(
        default=None,
        description="Планируемая дата платежа YYYY-MM-DD (по умолчанию отчётная дата)",
    )
    dry_run: Literal[True] = Field(
        default=True,
        description="Всегда true: только подготовка черновика без проведения и записи в БД",
    )

    @field_validator("invoice_number")
    @classmethod
    def validate_supplier_invoice(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not SUPPLIER_INVOICE_RE.match(cleaned):
            raise ValueError(
                "Допустимы только входящие счета поставщиков формата ВХ-XXXXX "
                "(например, ВХ-00005)."
            )
        return cleaned

    @field_validator("amount")
    @classmethod
    def validate_positive_kopecks(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        if not value.is_finite():
            raise ValueError("Сумма платежа должна быть конечным числом.")
        quantized = round_money(value)
        if quantized < Decimal("0.01") or value != quantized:
            raise ValueError(
                "Сумма платежа должна быть положительной и кратной копейке "
                "(не менее 0.01 RUB, не более 2 знаков после запятой)."
            )
        return quantized

    @field_validator("payment_date")
    @classmethod
    def validate_iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        date.fromisoformat(value.strip())
        return value.strip()


class PaymentDraftDocument(BaseModel):
    """Строгий серверный шаблон черновика платёжного поручения (НЕ проведённый документ)."""

    draft_id: str
    draft_uri: str
    review_endpoint: str
    status: Literal["pending_human_approval"] = "pending_human_approval"
    dry_run: Literal[True] = True
    executed: Literal[False] = False
    requires_human_approval: Literal[True] = True
    approvers: list[str] = Field(
        default_factory=lambda: ["Главный бухгалтер", "Финансовый директор"]
    )

    payer_name: Literal['ООО «ПромИнвест»'] = 'ООО «ПромИнвест»'
    payer_account: Literal["51"] = "51"
    recipient_name: str
    recipient_inn: str
    invoice_number: str
    invoice_date: str
    due_date: str
    invoice_amount: Decimal
    already_paid: Decimal
    remaining_before_payment: Decimal
    payment_amount: Decimal
    remaining_after_payment: Decimal
    currency: Literal["RUB"] = "RUB"
    payment_date: str
    purpose: str
    cash_51_balance_before: Decimal
    mutual_receivable_offset_warning: str | None = None

    @field_validator("recipient_inn")
    @classmethod
    def validate_inn(cls, value: str) -> str:
        if not INN_RE.match(value):
            raise ValueError(f"Некорректный формат ИНН получателя: {value}")
        return value

    @field_serializer(
        "invoice_amount",
        "already_paid",
        "remaining_before_payment",
        "payment_amount",
        "remaining_after_payment",
        "cash_51_balance_before",
    )
    def serialize_decimal(self, value: Decimal) -> float:
        return float(value)


class PaymentDraftStore:
    """Потокобезопасное in-memory хранилище черновиков с ограничением размера (без записи в БД)."""

    def __init__(self, max_entries: int = 500) -> None:
        self._lock = threading.RLock()
        self._max_entries = max(1, int(max_entries))
        self._drafts: dict[str, PaymentDraftDocument] = {}

    def save(self, draft: PaymentDraftDocument) -> None:
        with self._lock:
            if draft.draft_id in self._drafts:
                del self._drafts[draft.draft_id]
            while len(self._drafts) >= self._max_entries:
                oldest_key = next(iter(self._drafts))
                del self._drafts[oldest_key]
            self._drafts[draft.draft_id] = draft

    def get(self, draft_id: str) -> PaymentDraftDocument | None:
        with self._lock:
            return self._drafts.get(draft_id)

    def list_ids(self) -> list[str]:
        with self._lock:
            return list(self._drafts.keys())


class DraftPaymentTool(BaseTool):
    name = "draft_payment"
    description = (
        "Подготовка черновика платёжного поручения поставщику (строго dry_run=true, "
        "НЕ проводит платёж и НЕ изменяет данные). Все реквизиты подставляются сервером "
        "из invoices_received.csv и counterparties.csv."
    )
    args_schema = DraftPaymentArgs

    def __init__(
        self,
        repo: SqliteFinanceRepository,
        store: PaymentDraftStore,
        reporting_date: date,
    ) -> None:
        self._repo = repo
        self._store = store
        self._reporting_date = reporting_date

    def execute(self, args: DraftPaymentArgs) -> ToolExecutionResult:
        info = self._repo.get_received_invoice_for_draft(args.invoice_number)
        if not info["found"]:
            msg = f"Входящий счёт поставщика '{args.invoice_number}' не найден."
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=False,
                payload={"found": False, "message": msg, "invoice_number": args.invoice_number},
                warnings=[msg],
                subject_query=args.invoice_number,
            )

        remaining: Decimal = info["remaining"]
        if remaining <= Decimal("0.00"):
            err = (
                f"Счёт {args.invoice_number} ({info['recipient_name']}) уже полностью оплачен; "
                "черновик платежа не создан."
            )
            return ToolExecutionResult(
                tool_name=self.name,
                ok=False,
                has_data=False,
                payload={"error": err, "invoice_number": args.invoice_number},
                error=err,
                subject_query=args.invoice_number,
            )

        payment_amount = round_money(args.amount) if args.amount is not None else remaining
        if payment_amount < Decimal("0.01"):
            err = (
                "Сумма платежа должна составлять не менее 0.01 RUB "
                "(положительная сумма в копейках)."
            )
            return ToolExecutionResult(
                tool_name=self.name,
                ok=False,
                has_data=False,
                payload={"error": err, "invoice_number": args.invoice_number},
                error=err,
                subject_query=args.invoice_number,
            )
        if payment_amount > remaining:
            err = (
                f"Запрошенная сумма ({payment_amount:.2f} RUB) превышает неоплаченный остаток "
                f"по счёту {args.invoice_number} ({remaining:.2f} RUB)."
            )
            return ToolExecutionResult(
                tool_name=self.name,
                ok=False,
                has_data=False,
                payload={"error": err, "invoice_number": args.invoice_number},
                error=err,
                subject_query=args.invoice_number,
            )

        pay_date = args.payment_date or self._reporting_date.isoformat()
        remaining_after = round_money(remaining - payment_amount)
        is_partial = args.amount is not None and payment_amount < remaining
        purpose_prefix = "Частичная оплата" if is_partial else "Оплата"
        purpose = f"{purpose_prefix} по счёту {info['invoice_number']} от {info['invoice_date']}"

        # Детерминированный идентификатор черновика (SHA-256 от канонических реквизитов)
        fingerprint_src = (
            f"{info['invoice_number']}|{info['recipient_inn']}|"
            f"{payment_amount:.2f}|{pay_date}"
        )
        digest = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:12].upper()
        draft_id = f"PAY-DRAFT-{digest}"

        warnings: list[str] = [
            "Черновик платежа создан в режиме dry-run (не проведён, данные 1С не изменены). "
            "Требуется ручное согласование главного бухгалтера и финансового директора."
        ]

        mutual_warning: str | None = None
        mutual_dz: Decimal = info["mutual_receivable_total"]
        if mutual_dz > Decimal("0.00"):
            inv_list = ", ".join(info["mutual_receivable_ids"])
            mutual_warning = (
                f"Внимание (двойной контрагент): у {info['recipient_name']} имеется открытая "
                f"дебиторская задолженность перед компанией {mutual_dz:.2f} RUB ({inv_list}). "
                "Перед оплатой рассмотрите взаимозачёт."
            )
            warnings.append(mutual_warning)

        cash_51: Decimal = info["cash_51_balance"]
        if payment_amount > cash_51:
            warnings.append(
                f"Сумма платежа ({payment_amount:.2f} RUB) превышает остаток на счёте 51 "
                f"({cash_51:.2f} RUB)."
            )

        doc = PaymentDraftDocument(
            draft_id=draft_id,
            draft_uri=f"draft://payment/{draft_id}",
            review_endpoint=f"/drafts/{draft_id}",
            recipient_name=info["recipient_name"],
            recipient_inn=info["recipient_inn"],
            invoice_number=info["invoice_number"],
            invoice_date=info["invoice_date"],
            due_date=info["due_date"],
            invoice_amount=info["invoice_amount"],
            already_paid=info["already_paid"],
            remaining_before_payment=remaining,
            payment_amount=payment_amount,
            remaining_after_payment=remaining_after,
            payment_date=pay_date,
            purpose=purpose,
            cash_51_balance_before=cash_51,
            mutual_receivable_offset_warning=mutual_warning,
        )
        self._store.save(doc)

        pay_expr = (
            f"{payment_amount:.2f}"
            if args.amount is not None
            else f"{info['invoice_amount']:.2f} - {info['already_paid']:.2f}"
        )
        pay_desc = (
            f"Запрошенная сумма черновика платежа {draft_id} по счёту "
            f"{info['invoice_number']} (dry-run, без проведения)"
            if args.amount is not None
            else f"Сумма черновика платежа {draft_id} по счёту "
            f"{info['invoice_number']} (dry-run, без проведения)"
        )
        calcs = [
            Calculation(
                operation="payment_draft_amount",
                expression=pay_expr,
                result=payment_amount,
                currency="RUB",
                description=pay_desc,
                source_file="invoices_received.csv",
                record_ids=[info["invoice_number"]],
            ),
            Calculation(
                operation="invoice_remaining_before_payment",
                expression=f"{info['invoice_amount']:.2f} - {info['already_paid']:.2f}",
                result=remaining,
                currency="RUB",
                description=(
                    f"Неоплаченный остаток по счёту {info['invoice_number']} до платежа"
                ),
                source_file="invoices_received.csv",
                record_ids=[info["invoice_number"]],
            ),
            Calculation(
                operation="invoice_remaining_after_payment",
                expression=f"{remaining:.2f} - {payment_amount:.2f}",
                result=remaining_after,
                currency="RUB",
                description=(
                    f"Остаток по счёту {info['invoice_number']} после платежа (расчётно)"
                ),
                source_file="invoices_received.csv",
                record_ids=[info["invoice_number"]],
            ),
        ]
        sources = [
            DataSource(file="invoices_received.csv", record_ids=[info["invoice_number"]]),
            DataSource(file="counterparties.csv", record_ids=[info["recipient_inn"]]),
            DataSource(file="account_balances.csv", record_ids=["51"]),
        ]
        if info["mutual_receivable_ids"]:
            sources.append(
                DataSource(file="receivables.csv", record_ids=list(info["mutual_receivable_ids"]))
            )

        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=True,
            payload=doc.model_dump(mode="json"),
            calculations=calcs,
            sources=sources,
            warnings=warnings,
            subject_query=args.invoice_number,
        )
