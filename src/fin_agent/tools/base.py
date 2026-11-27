"""Базовые абстракции инструментов и реестр ToolRegistry."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ValidationError

from fin_agent.interfaces import ToolExecutionResult
from fin_agent.schemas import ToolCallTrace


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    return str(obj)


def serialize_tool_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, default=_json_default)


class BaseTool(ABC):
    """Базовый класс инструмента с Pydantic-валидацией аргументов."""

    name: str
    description: str
    args_schema: type[BaseModel]

    @abstractmethod
    def execute(self, args: BaseModel) -> ToolExecutionResult: ...

    def openai_schema(self) -> dict[str, Any]:
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Реестр инструментов: генерация схем и безопасный диспетчинг вызовов."""

    def __init__(self, tools: list[BaseTool]) -> None:
        self._tools: dict[str, BaseTool] = {tool.name: tool for tool in tools}

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [tool.openai_schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def dispatch(
        self, tool_name: str, raw_arguments: str
    ) -> tuple[ToolExecutionResult, ToolCallTrace]:
        started = time.perf_counter()
        parsed_args: dict[str, Any] = {}

        tool = self._tools.get(tool_name)
        if tool is None:
            elapsed = (time.perf_counter() - started) * 1000
            err = f"Неизвестный инструмент: '{tool_name}'."
            return (
                ToolExecutionResult(
                    tool_name=tool_name,
                    ok=False,
                    has_data=False,
                    payload={"error": err},
                    error=err,
                ),
                ToolCallTrace(
                    tool_name=tool_name,
                    arguments={},
                    duration_ms=round(elapsed, 2),
                    ok=False,
                    error=err,
                ),
            )

        try:
            parsed_args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            if not isinstance(parsed_args, dict):
                raise ValueError("Аргументы инструмента должны быть JSON-объектом.")
            validated = tool.args_schema.model_validate(parsed_args)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            elapsed = (time.perf_counter() - started) * 1000
            err = f"Некорректные аргументы инструмента '{tool_name}': {exc}"
            return (
                ToolExecutionResult(
                    tool_name=tool_name,
                    ok=False,
                    has_data=False,
                    payload={"error": err},
                    error=err,
                ),
                ToolCallTrace(
                    tool_name=tool_name,
                    arguments=parsed_args if isinstance(parsed_args, dict) else {},
                    duration_ms=round(elapsed, 2),
                    ok=False,
                    error=err,
                ),
            )

        try:
            result = tool.execute(validated)
        except Exception as exc:  # noqa: BLE001 — инструмент не должен ронять агента
            elapsed = (time.perf_counter() - started) * 1000
            err = f"Ошибка выполнения инструмента '{tool_name}': {exc}"
            return (
                ToolExecutionResult(
                    tool_name=tool_name,
                    ok=False,
                    has_data=False,
                    payload={"error": err},
                    error=err,
                ),
                ToolCallTrace(
                    tool_name=tool_name,
                    arguments=validated.model_dump(exclude_none=True),
                    duration_ms=round(elapsed, 2),
                    ok=False,
                    error=err,
                ),
            )

        elapsed = (time.perf_counter() - started) * 1000
        return (
            result,
            ToolCallTrace(
                tool_name=tool_name,
                arguments=validated.model_dump(exclude_none=True),
                duration_ms=round(elapsed, 2),
                ok=result.ok,
                error=result.error,
            ),
        )
