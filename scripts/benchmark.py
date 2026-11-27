"""Бенчмарк латентности и стоимости по 3 эталонным типам вопросов из TASK.md.

Пример запуска (требуется живой настроенный LLM_API_KEY в .env):
    uv run python scripts/benchmark.py --url http://127.0.0.1:8000/ask --runs 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

BENCHMARK_QUESTIONS = [
    (
        "Простой расчётный (1 инструмент)",
        "Сколько дебиторской задолженности у контрагента «Ромашка»?",
    ),
    ("RAG-вопрос с цитатами", "Что делать при просрочке дебиторки 45 дней?"),
    ("Многошаговый", "Топ-5 должников по сумме просрочки"),
]


@dataclass
class QuestionBenchmarkStats:
    label: str
    question: str
    total_runs: int
    ok_runs: int
    failed_runs: int
    missing_traces: int
    median_s: float | None
    max_s: float | None
    avg_tokens: int | None
    avg_cost_usd: float | None


def find_trace_by_id(trace_path: Path, trace_id: str | None) -> dict[str, Any] | None:
    """Находит запись трейса строго по `trace_id` (не подставляет чужую последнюю строку)."""
    if not trace_id or not trace_path.exists():
        return None
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("trace_id") == trace_id:
            return entry
    return None


def run_benchmark(
    client: httpx.Client,
    url: str,
    runs: int,
    trace_path: Path,
    questions: list[tuple[str, str]] | None = None,
) -> list[QuestionBenchmarkStats]:
    """Выполняет прогоны и учитывает в статистике успеха только HTTP 200 + status == 'ok'."""
    items = questions or BENCHMARK_QUESTIONS
    all_stats: list[QuestionBenchmarkStats] = []

    for label, question in items:
        ok_latencies: list[float] = []
        ok_tokens: list[int] = []
        ok_costs: list[float] = []
        ok_runs = 0
        failed_runs = 0
        missing_traces = 0

        for i in range(runs):
            t0 = time.perf_counter()
            try:
                resp = client.post(url, json={"question": question})
            except httpx.HTTPError as exc:
                failed_runs += 1
                print(f"[{label}] run {i + 1}/{runs}: HTTP ERROR {exc}")
                continue
            elapsed = time.perf_counter() - t0

            try:
                body = resp.json()
            except ValueError:
                failed_runs += 1
                print(f"[{label}] run {i + 1}/{runs}: HTTP {resp.status_code} invalid JSON")
                continue

            app_status = body.get("status")
            trace_id = resp.headers.get("X-Trace-Id")

            if resp.status_code != 200 or app_status != "ok":
                failed_runs += 1
                print(
                    f"[{label}] run {i + 1}/{runs}: FAILED "
                    f"http={resp.status_code} status={app_status} trace_id={trace_id}"
                )
                continue

            ok_runs += 1
            ok_latencies.append(elapsed)

            trace = find_trace_by_id(trace_path, trace_id)
            if trace is None:
                missing_traces += 1
                print(
                    f"[{label}] run {i + 1}/{runs}: {elapsed:.2f}s status=ok "
                    f"(WARNING: трейс trace_id={trace_id} не найден)"
                )
            else:
                ok_tokens.append(int(trace["usage"]["total_tokens"]))
                ok_costs.append(float(trace["estimated_cost_usd"]))
                print(
                    f"[{label}] run {i + 1}/{runs}: {elapsed:.2f}s status=ok "
                    f"tokens={trace['usage']['total_tokens']}"
                )

        all_stats.append(
            QuestionBenchmarkStats(
                label=label,
                question=question,
                total_runs=runs,
                ok_runs=ok_runs,
                failed_runs=failed_runs,
                missing_traces=missing_traces,
                median_s=statistics.median(ok_latencies) if ok_latencies else None,
                max_s=max(ok_latencies) if ok_latencies else None,
                avg_tokens=(
                    round(statistics.mean(ok_tokens))
                    if ok_tokens and missing_traces == 0
                    else None
                ),
                avg_cost_usd=(
                    statistics.mean(ok_costs)
                    if ok_costs and missing_traces == 0
                    else None
                ),
            )
        )

    return all_stats


def format_markdown_table(stats: list[QuestionBenchmarkStats]) -> str:
    header = (
        "| Тип вопроса | Вопрос | Успешно | Медиана, с | Макс, с | "
        "Сред. токенов | Сред. стоимость, $ |"
    )
    rows: list[str] = [
        header,
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        med_str = f"{s.median_s:.2f}" if s.median_s is not None else "N/A"
        max_str = f"{s.max_s:.2f}" if s.max_s is not None else "N/A"
        tok_str = str(s.avg_tokens) if s.avg_tokens is not None else "N/A (нет трейса)"
        cost_str = (
            f"{s.avg_cost_usd:.6f}" if s.avg_cost_usd is not None else "N/A (нет трейса)"
        )
        rows.append(
            f"| {s.label} | {s.question} | {s.ok_runs}/{s.total_runs} | "
            f"{med_str} | {max_str} | {tok_str} | {cost_str} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Замер латентности, токенов и стоимости POST /ask")
    parser.add_argument("--url", default="http://127.0.0.1:8000/ask")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--trace-log", default="logs/traces.jsonl")
    args = parser.parse_args()

    trace_path = Path(args.trace_log)
    with httpx.Client(timeout=60.0) as client:
        stats = run_benchmark(
            client=client,
            url=args.url,
            runs=args.runs,
            trace_path=trace_path,
        )

    print("\n=== Таблица для README ===\n")
    print(format_markdown_table(stats))

    has_errors = any(s.failed_runs > 0 or s.missing_traces > 0 for s in stats)
    if has_errors:
        print(
            "\nВНИМАНИЕ: зафиксированы неуспешные прогоны или отсутствующие трейсы — "
            "таблица не полна.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
