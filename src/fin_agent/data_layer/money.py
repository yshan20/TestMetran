"""Точная денежная арифметика на Decimal без ошибок округления float."""

from __future__ import annotations

from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal

PENNY = Decimal("0.01")


def to_decimal(value: str | int | float | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value).strip())


def round_money(value: Decimal) -> Decimal:
    return value.quantize(PENNY, rounding=ROUND_HALF_UP)


def sum_money(values: Iterable[Decimal]) -> Decimal:
    total = Decimal("0.00")
    for item in values:
        total += item
    return round_money(total)


def build_sum_expression(values: list[Decimal], max_terms: int = 8) -> str:
    if not values:
        return "0.00"
    formatted = [f"{round_money(v):.2f}" for v in values]
    if len(formatted) <= max_terms:
        return " + ".join(formatted)
    head = " + ".join(formatted[:max_terms])
    return f"{head} + ... ({len(formatted)} слагаемых)"
