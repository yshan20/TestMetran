"""Read-only MCP-сервер (JSON-RPC 2.0 over stdio) для доступа к финансовым данным 1С.

Запуск:
    uv run python -m fin_agent.mcp_server.server
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

from fin_agent.config import Settings
from fin_agent.data_layer.loader import load_csvs_into_sqlite
from fin_agent.data_layer.repository import SqliteFinanceRepository


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    return str(obj)


def create_mcp_server(
    data_dir: Path | None = None,
    reporting_date: date | None = None,
) -> MCPServer:
    """Создаёт read-only `MCPServer` с инструментами `debt_snapshot` и `overdue_registry`."""
    cfg = Settings()
    resolved_dir = data_dir or cfg.data_dir
    resolved_date = reporting_date or cfg.reporting_date

    conn = load_csvs_into_sqlite(resolved_dir, resolved_date)
    repo = SqliteFinanceRepository(conn, resolved_date)

    server = MCPServer(
        name="fin-agent-1c-mcp",
        version="0.1.0",
        instructions=(
            "Read-only MCP-сервер для учётной выгрузки 1С ООО «ПромИнвест» "
            "(отчётная дата 31.07.2026). Все расчёты выполняются кодом в Decimal."
        ),
    )

    @server.tool(
        name="debt_snapshot",
        description=(
            "Сводный снимок задолженности (ДЗ, КЗ, просрочка, остаток сч. 51, "
            "оценочный резерв по ст. 266 НК РФ и KPI) по компании или по конкретному контрагенту."
        ),
    )
    def debt_snapshot(counterparty: str | None = None) -> str:
        snapshot = repo.get_debt_snapshot(counterparty=counterparty)
        return json.dumps(snapshot, ensure_ascii=False, default=_json_default)

    @server.tool(
        name="overdue_registry",
        description=(
            "Реестр просроченной ДЗ по стадиям регламента (Стадии 1–5) с оценочным "
            "расчётом неустойки 0,1%/день для просрочки от 30 дней "
            "(если иное не установлено договором)."
        ),
    )
    def overdue_registry(min_overdue_days: int = 1) -> str:
        registry = repo.get_overdue_registry(min_overdue_days=max(1, int(min_overdue_days)))
        return json.dumps(registry, ensure_ascii=False, default=_json_default)

    return server


def main() -> None:
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
