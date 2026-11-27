"""CLI-интерфейс приложения: ask, serve, check."""

from __future__ import annotations

import json

import typer
import uvicorn

from fin_agent.bootstrap import build_runtime
from fin_agent.config import Settings
from fin_agent.data_layer.loader import load_csvs_into_sqlite
from fin_agent.data_layer.repository import SqliteFinanceRepository
from fin_agent.rag.chunker import load_markdown_chunks

app = typer.Typer(
    name="fin-agent",
    help="Финансовый ИИ-агент по выгрузке 1С и внутренним регламентам.",
    no_args_is_help=True,
)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Вопрос к финансовому агенту"),
) -> None:
    """Задать один вопрос через CLI и вывести структурированный JSON-ответ."""
    runtime = build_runtime()
    response = runtime.orchestrator.ask(question)
    typer.echo(json.dumps(response.model_dump(mode="json"), ensure_ascii=False, indent=2))


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Хост HTTP-сервера"),
    port: int = typer.Option(8000, help="Порт HTTP-сервера"),
) -> None:
    """Запустить HTTP-сервер FastAPI (POST /ask, GET /health)."""
    uvicorn.run("fin_agent.api.app:app", host=host, port=port, reload=False)


@app.command()
def check() -> None:
    """Быстрая автономная проверка загрузки CSV, read-only SQLite и чанкинга регламентов."""
    cfg = Settings()
    conn = load_csvs_into_sqlite(cfg.data_dir, cfg.reporting_date)
    repo = SqliteFinanceRepository(conn, cfg.reporting_date)
    chunks = load_markdown_chunks(cfg.docs_dir)

    romashka = repo.query_receivables(counterparty="Ромашка")
    overdue = repo.query_receivables(status="overdue")
    summary = {
        "reporting_date": cfg.reporting_date.isoformat(),
        "romashka_dz": float(romashka["total"]),
        "overdue_dz_total": float(overdue["total"]),
        "rag_chunks_count": len(chunks),
        "embedding_provider": cfg.embedding_provider,
        "llm_model": cfg.llm_model,
        "llm_base_url": cfg.llm_base_url,
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command()
def mcp_serve() -> None:
    """Запустить read-only MCP-сервер (JSON-RPC 2.0 over stdio)."""
    from fin_agent.mcp_server.server import main as run_mcp_server

    run_mcp_server()


@app.command()
def mcp_check() -> None:
    """Проверить реальный MCP handshake (initialize -> tools/list -> tools/call debt_snapshot)."""
    from fin_agent.mcp_server.client import MCPStdioClient

    client = MCPStdioClient()
    tools = client.list_tools()
    snapshot = client.call_tool("debt_snapshot", {})
    typer.echo(
        json.dumps(
            {
                "mcp_tools": [t["name"] for t in tools],
                "debt_snapshot": snapshot,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
