"""Composition root: сборка всех слоёв приложения через зависимости (DI)."""

from __future__ import annotations

from dataclasses import dataclass

from fin_agent.agent.orchestrator import FinanceAgentOrchestrator
from fin_agent.config import Settings
from fin_agent.data_layer.loader import load_csvs_into_sqlite
from fin_agent.data_layer.repository import SqliteFinanceRepository
from fin_agent.interfaces import LLMClientProtocol
from fin_agent.llm.openai_client import OpenAICompatibleLLMClient
from fin_agent.logging_setup import TraceWriter, setup_logging
from fin_agent.rag.chunker import load_markdown_chunks
from fin_agent.rag.embedder import create_embedder
from fin_agent.rag.store import InMemoryVectorStore
from fin_agent.tools.base import ToolRegistry
from fin_agent.tools.finance_tools import build_finance_tools
from fin_agent.tools.rag_tools import SearchRegulationsTool


@dataclass
class AppRuntime:
    settings: Settings
    repository: SqliteFinanceRepository
    vector_store: InMemoryVectorStore
    tool_registry: ToolRegistry
    orchestrator: FinanceAgentOrchestrator


def build_runtime(
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
) -> AppRuntime:
    cfg = settings or Settings()
    setup_logging(cfg.log_level)

    conn = load_csvs_into_sqlite(cfg.data_dir, cfg.reporting_date)
    repo = SqliteFinanceRepository(conn, cfg.reporting_date)

    chunks = load_markdown_chunks(cfg.docs_dir)
    embedder = create_embedder(cfg.embedding_provider, cfg.embedding_model)
    store = InMemoryVectorStore(embedder=embedder)
    store.index(chunks)

    tools = [*build_finance_tools(repo), SearchRegulationsTool(store, default_top_k=cfg.rag_top_k)]
    registry = ToolRegistry(tools)

    client = llm_client or OpenAICompatibleLLMClient(cfg)
    trace_writer = TraceWriter(cfg.trace_log_path)
    orchestrator = FinanceAgentOrchestrator(
        settings=cfg,
        llm_client=client,
        tool_registry=registry,
        trace_writer=trace_writer,
    )
    return AppRuntime(
        settings=cfg,
        repository=repo,
        vector_store=store,
        tool_registry=registry,
        orchestrator=orchestrator,
    )
