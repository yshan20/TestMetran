"""Настройка логирования и записи JSONL-трейсов запросов."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from fin_agent.schemas import RequestTrace


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class TraceWriter:
    """Потокобезопасно записывает структурированную трассу каждого запроса в JSONL."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._logger = logging.getLogger("fin_agent.trace")
        self._lock = threading.Lock()

    def record(self, trace: RequestTrace) -> None:
        self._logger.info(
            "trace_id=%s status=%s steps=%d tools=%d tokens=%d cost_usd=%.6f latency_ms=%.1f",
            trace.trace_id,
            trace.status,
            trace.steps,
            len(trace.tool_calls),
            trace.usage.total_tokens,
            trace.estimated_cost_usd,
            trace.latency_ms,
        )
        if self._path is None:
            return
        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(trace.model_dump_json() + "\n")
        except OSError as exc:
            self._logger.warning("Не удалось записать трейс в %s: %s", self._path, exc)
