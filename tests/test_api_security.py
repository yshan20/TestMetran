"""Автотесты FastAPI-слоя и входной валидации безопасности."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from fin_agent.api.app import create_app
from fin_agent.bootstrap import build_runtime
from fin_agent.config import Settings
from fin_agent.schemas import LLMResponse, TokenUsage


class StaticMockLLM:
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "answer": "Тестовый ответ",
                    "status": "ok",
                    "document_quotes": [],
                    "warnings": [],
                },
                ensure_ascii=False,
            ),
            usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )


def _client(tmp_path: Path, max_question_length: int = 100) -> TestClient:
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=Path("data"),
        docs_dir=Path("docs"),
        reporting_date=date(2026, 7, 31),
        max_question_length=max_question_length,
        trace_log_path=tmp_path / "traces.jsonl",
    )
    runtime = build_runtime(cfg, llm_client=StaticMockLLM())
    app = create_app(orchestrator=runtime.orchestrator, settings=cfg)
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_rejects_empty_and_too_long_question(tmp_path: Path) -> None:
    with _client(tmp_path, max_question_length=100) as client:
        r_empty = client.post("/ask", json={"question": "   "})
        assert r_empty.status_code == 422
        assert r_empty.json()["status"] == "error"

        r_long = client.post("/ask", json={"question": "а" * 150})
        assert r_long.status_code == 422
        body = r_long.json()
        assert set(body.keys()) == {"answer", "status", "calculations", "sources", "warnings"}
        assert body["status"] == "error"
        assert body["warnings"]


def test_dynamic_max_question_length_below_and_above_1000(tmp_path: Path) -> None:
    # Настройка ниже 1000: ровно 10 проходит, 11 -> 422 в общей схеме AskResponse (без bare detail)
    with _client(tmp_path, max_question_length=10) as client:
        ok_resp = client.post("/ask", json={"question": "а" * 10})
        assert ok_resp.status_code == 200

        bad_resp = client.post("/ask", json={"question": "а" * 11})
        assert bad_resp.status_code == 422
        body = bad_resp.json()
        assert "detail" not in body
        assert set(body.keys()) == {"answer", "status", "calculations", "sources", "warnings"}
        assert body["status"] == "error"
        assert body["calculations"] == []
        assert body["sources"] == []
        assert any("10" in w for w in body["warnings"])

    # Настройка выше 1000: 1100 проходит (жёсткий порог 1000 снят), 1201 -> 422 в схеме AskResponse
    with _client(tmp_path, max_question_length=1200) as client:
        ok_resp = client.post("/ask", json={"question": "б" * 1100})
        assert ok_resp.status_code == 200

        bad_resp = client.post("/ask", json={"question": "б" * 1201})
        assert bad_resp.status_code == 422
        body = bad_resp.json()
        assert "detail" not in body
        assert set(body.keys()) == {"answer", "status", "calculations", "sources", "warnings"}
        assert body["status"] == "error"
        assert any("1200" in w for w in body["warnings"])


def test_valid_ask_returns_required_schema(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        resp = client.post("/ask", json={"question": "Сколько должна Ромашка?"})
        assert resp.status_code == 200
        body = resp.json()
        for required_key in ("answer", "status", "calculations", "sources", "warnings"):
            assert required_key in body


def test_tracing_correlates_rejected_422_and_avoids_double_writes(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"

    class CountingMockLLM(StaticMockLLM):
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            return super().chat(*args, **kwargs)

    llm = CountingMockLLM()
    cfg = Settings(
        embedding_provider="lexical",
        data_dir=Path("data"),
        docs_dir=Path("docs"),
        reporting_date=date(2026, 7, 31),
        max_question_length=10,
        trace_log_path=trace_file,
    )
    runtime = build_runtime(cfg, llm_client=llm)
    app = create_app(orchestrator=runtime.orchestrator, settings=cfg)

    with TestClient(app) as client:
        # 1. Пустой вопрос -> 422 + X-Trace-Id + строка JSONL с нулевыми токенами и витками
        r_empty = client.post("/ask", json={"question": "   "})
        assert r_empty.status_code == 422
        tid_empty = r_empty.headers.get("X-Trace-Id")
        assert tid_empty
        assert llm.calls == 0

        # 2. Превышение настроенного max_question_length=10 -> 422 + X-Trace-Id + строка JSONL
        r_long = client.post("/ask", json={"question": "а" * 11})
        assert r_long.status_code == 422
        tid_long = r_long.headers.get("X-Trace-Id")
        assert tid_long and tid_long != tid_empty
        assert llm.calls == 0

        # 3. Обычный валидный запрос -> 200 + X-Trace-Id + ровно одна строка JSONL (без дублей)
        r_ok = client.post("/ask", json={"question": "Ромашка?"})
        assert r_ok.status_code == 200
        tid_ok = r_ok.headers.get("X-Trace-Id")
        assert tid_ok
        assert llm.calls == 1

    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3, f"Ожидалось ровно 3 записи без дублей, получено {len(lines)}"
    by_id = {row["trace_id"]: row for row in lines}
    assert set(by_id.keys()) == {tid_empty, tid_long, tid_ok}

    for rej_tid in (tid_empty, tid_long):
        row = by_id[rej_tid]
        assert row["status"] == "error"
        assert row["steps"] == 0
        assert row["tool_calls"] == []
        assert row["usage"] == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        assert row["estimated_cost_usd"] == 0.0
        assert row["error"]

    ok_row = by_id[tid_ok]
    assert ok_row["steps"] == 1
    assert ok_row["usage"]["total_tokens"] == 20
