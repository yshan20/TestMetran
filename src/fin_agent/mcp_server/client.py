"""MCP-клиент (JSON-RPC 2.0 over stdio) и адаптеры инструментов для `ToolRegistry`."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client
from pydantic import BaseModel, Field

from fin_agent.data_layer.money import round_money
from fin_agent.interfaces import ToolExecutionResult
from fin_agent.schemas import Calculation, DataSource
from fin_agent.tools.base import BaseTool


class MCPClientError(RuntimeError):
    """Ошибка взаимодействия с MCP-сервером (таймаут, протокол, отказ инструмента)."""


class MCPStdioClient:
    """Клиент протокола MCP over stdio (`initialize` -> `tools/list` / `tools/call`)."""

    def __init__(
        self,
        command: str | None = None,
        args: list[str] | None = None,
        cwd: Path | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._command = command or sys.executable
        self._args = args or ["-m", "fin_agent.mcp_server.server"]
        self._cwd = str(cwd) if cwd else None
        self._timeout = timeout_seconds

    SENSITIVE_ENV_MARKERS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD")

    def _safe_env(self) -> dict[str, str]:
        """Исключает LLM-ключи и секреты из окружения дочернего MCP-процесса."""
        return {
            k: v
            for k, v in os.environ.items()
            if not any(marker in k.upper() for marker in self.SENSITIVE_ENV_MARKERS)
        }

    def _params(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=self._command,
            args=self._args,
            env=self._safe_env(),
            cwd=self._cwd,
        )

    async def alist_tools(self) -> list[dict[str, Any]]:
        async with stdio_client(self._params()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.list_tools()
                return [
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "inputSchema": getattr(tool, "input_schema", None)
                        or getattr(tool, "inputSchema", {}),
                    }
                    for tool in result.tools
                ]

    async def acall_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async with stdio_client(self._params()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                call_result = await session.call_tool(tool_name, arguments=arguments)
                if getattr(call_result, "is_error", False) or getattr(
                    call_result, "isError", False
                ):
                    raise MCPClientError(f"MCP-инструмент '{tool_name}' вернул ошибку.")
                text_parts = [
                    getattr(block, "text", "")
                    for block in call_result.content
                    if getattr(block, "text", None)
                ]
                raw = "\n".join(text_parts).strip()
                if not raw:
                    raise MCPClientError(f"Пустой ответ MCP-инструмента '{tool_name}'.")
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise MCPClientError(
                        f"Невалидный JSON от MCP-инструмента '{tool_name}': {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise MCPClientError(
                        f"Ожидался JSON-объект от MCP-инструмента '{tool_name}'."
                    )
                return parsed

    def list_tools(self) -> list[dict[str, Any]]:
        return self._run_sync(self.alist_tools())

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._run_sync(self.acall_tool(tool_name, arguments))

    def _run_sync(self, coro: Any) -> Any:
        async def _guarded() -> Any:
            return await asyncio.wait_for(coro, timeout=self._timeout)

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_guarded())

        # Если вызывается внутри активного event loop (например, FastAPI/anyio worker)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, _guarded())
            return future.result(timeout=self._timeout + 2.0)


class DebtSnapshotArgs(BaseModel):
    counterparty: str | None = Field(
        default=None,
        description="Контрагент (имя/ИНН) или null для сводки по всей компании",
    )


class MCPDebtSnapshotTool(BaseTool):
    name = "debt_snapshot"
    description = (
        "MCP-инструмент сводки задолженности (ДЗ, КЗ, остаток сч. 51, оценочный резерв, KPI) "
        "по компании или контрагенту через протокол MCP (JSON-RPC 2.0 / stdio)."
    )
    args_schema = DebtSnapshotArgs

    def __init__(self, client: MCPStdioClient) -> None:
        self._client = client

    def execute(self, args: DebtSnapshotArgs) -> ToolExecutionResult:
        subj = (args.counterparty or "").strip() or None
        payload = self._client.call_tool(
            "debt_snapshot",
            {"counterparty": subj} if subj else {},
        )
        if payload.get("ambiguous"):
            msg = str(
                payload.get(
                    "message",
                    f"Запрос '{subj}' неоднозначен; уточните наименование или ИНН.",
                )
            )
            cand_inns = [str(x) for x in payload.get("candidate_inns", []) if x]
            cand_sources = (
                [DataSource(file="counterparties.csv", record_ids=cand_inns)]
                if cand_inns
                else []
            )
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=True,
                payload=payload,
                calculations=[],
                sources=cand_sources,
                warnings=[msg],
                subject_query=subj,
            )

        if not payload.get("found"):
            msg = str(payload.get("message", f"Контрагент '{subj}' не найден."))
            return ToolExecutionResult(
                tool_name=self.name,
                ok=True,
                has_data=False,
                payload=payload,
                warnings=[msg],
                subject_query=subj,
            )

        calcs: list[Calculation] = []
        sources: list[DataSource] = []
        warnings: list[str] = []

        if payload.get("scope") == "counterparty":
            dz = round_money(Decimal(str(payload["receivable_total"])))
            kz = round_money(Decimal(str(payload["payable_total"])))
            calcs.append(
                Calculation(
                    operation="mcp_counterparty_receivables",
                    expression=str(payload.get("receivable_expression", f"{dz:.2f}")),
                    result=dz,
                    currency="RUB",
                    description=f"ДЗ ({payload['counterparty']}, через MCP)",
                    source_file="receivables.csv",
                    record_ids=list(payload.get("receivable_ids", [])),
                )
            )
            calcs.append(
                Calculation(
                    operation="mcp_counterparty_payables",
                    expression=str(payload.get("payable_expression", f"{kz:.2f}")),
                    result=kz,
                    currency="RUB",
                    description=f"КЗ ({payload['counterparty']}, через MCP)",
                    source_file="invoices_received.csv",
                    record_ids=list(payload.get("payable_ids", [])),
                )
            )
            if payload.get("inn"):
                sources.append(
                    DataSource(file="counterparties.csv", record_ids=[str(payload["inn"])])
                )
            if payload.get("receivable_ids"):
                sources.append(
                    DataSource(file="receivables.csv", record_ids=list(payload["receivable_ids"]))
                )
            if payload.get("payable_ids"):
                sources.append(
                    DataSource(
                        file="invoices_received.csv",
                        record_ids=list(payload["payable_ids"]),
                    )
                )
        else:
            total_dz = round_money(Decimal(str(payload["total_receivables"])))
            overdue_dz = round_money(Decimal(str(payload["overdue_receivables"])))
            total_kz = round_money(Decimal(str(payload["total_payables"])))
            overdue_kz = round_money(Decimal(str(payload.get("overdue_payables", 0))))
            reserve = round_money(Decimal(str(payload["estimated_reserve"])))
            overdue_rec_ids = list(payload.get("overdue_receivable_record_ids", []))
            overdue_pay_ids = list(payload.get("overdue_payable_record_ids", []))
            calcs.extend(
                [
                    Calculation(
                        operation="mcp_total_receivables",
                        expression=str(
                            payload.get("total_receivables_expression", f"{total_dz:.2f}")
                        ),
                        result=total_dz,
                        currency="RUB",
                        description="Общая ДЗ на 31.07.2026 (MCP debt_snapshot)",
                        source_file="receivables.csv",
                        record_ids=list(payload.get("receivable_record_ids", [])),
                    ),
                    Calculation(
                        operation="mcp_overdue_receivables",
                        expression=str(
                            payload.get("overdue_receivables_expression", f"{overdue_dz:.2f}")
                        ),
                        result=overdue_dz,
                        currency="RUB",
                        description="Просроченная ДЗ на 31.07.2026 (MCP debt_snapshot)",
                        source_file="receivables.csv",
                        record_ids=overdue_rec_ids,
                    ),
                    Calculation(
                        operation="mcp_total_payables",
                        expression=str(
                            payload.get("total_payables_expression", f"{total_kz:.2f}")
                        ),
                        result=total_kz,
                        currency="RUB",
                        description="Общая КЗ поставщикам на 31.07.2026 (MCP debt_snapshot)",
                        source_file="invoices_received.csv",
                        record_ids=list(payload.get("payable_record_ids", [])),
                    ),
                    Calculation(
                        operation="mcp_overdue_payables",
                        expression=str(
                            payload.get("overdue_payables_expression", f"{overdue_kz:.2f}")
                        ),
                        result=overdue_kz,
                        currency="RUB",
                        description="Просроченная КЗ поставщикам на 31.07.2026 (MCP debt_snapshot)",
                        source_file="invoices_received.csv",
                        record_ids=overdue_pay_ids,
                    ),
                    Calculation(
                        operation="mcp_estimated_reserve",
                        expression=str(payload.get("reserve_expression", f"{reserve:.2f}")),
                        result=reserve,
                        currency="RUB",
                        description=(
                            "Оценочный резерв по сомнительным долгам (MCP, допущение п. 4.2 УП)"
                        ),
                        source_file="receivables.csv",
                        record_ids=list(payload.get("reserve_record_ids", [])),
                    ),
                ]
            )
            if payload.get("receivable_record_ids"):
                sources.append(
                    DataSource(
                        file="receivables.csv",
                        record_ids=list(payload["receivable_record_ids"]),
                    )
                )
            if payload.get("payable_record_ids"):
                sources.append(
                    DataSource(
                        file="invoices_received.csv",
                        record_ids=list(payload["payable_record_ids"]),
                    )
                )
            sources.append(DataSource(file="account_balances.csv", record_ids=["51"]))
            if payload.get("data_limitation"):
                warnings.append(str(payload["data_limitation"]))

        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=True,
            payload=payload,
            calculations=calcs,
            sources=sources,
            warnings=warnings,
            subject_query=subj,
        )
