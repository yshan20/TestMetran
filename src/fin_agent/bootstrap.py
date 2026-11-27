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
from fin_agent.mcp_server.client import MCPDebtSnapshotTool, MCPStdioClient
from fin_agent.rag.chunker import load_markdown_chunks
from fin_agent.rag.embedder import create_embedder
from fin_agent.rag.store import InMemoryVectorStore
from fin_agent.tools.base import BaseTool, ToolRegistry
from fin_agent.tools.finance_tools import build_finance_tools
from fin_agent.tools.payment_draft import DraftPaymentTool, PaymentDraftStore
from fin_agent.tools.rag_tools import SearchRegulationsTool


@dataclass
class AppRuntime:
    settings: Settings
    repository: SqliteFinanceRepository
    vector_store: InMemoryVectorStore
    draft_store: PaymentDraftStore
    tool_registry: ToolRegistry
    orchestrator: FinanceAgentOrchestrator


def build_runtime(
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    extra_tools: list[BaseTool] | None = None,
) -> AppRuntime:
    cfg = settings or Settings()
    setup_logging(cfg.log_level)

    conn = load_csvs_into_sqlite(cfg.data_dir, cfg.reporting_date)
    repo = SqliteFinanceRepository(conn, cfg.reporting_date)
    draft_store = PaymentDraftStore()

    chunks = load_markdown_chunks(cfg.docs_dir)
    embedder = create_embedder(cfg.embedding_provider, cfg.embedding_model)
    store = InMemoryVectorStore(embedder=embedder)
    store.index(chunks)

    tools: list[BaseTool] = [
        *build_finance_tools(repo),
        DraftPaymentTool(repo, draft_store, cfg.reporting_date),
        SearchRegulationsTool(store, default_top_k=cfg.rag_top_k),
    ]
    if cfg.mcp_enabled:
        mcp_client = MCPStdioClient(timeout_seconds=cfg.mcp_timeout_seconds)
        tools.append(MCPDebtSnapshotTool(mcp_client))
    if extra_tools:
        tools.extend(extra_tools)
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
        draft_store=draft_store,
        tool_registry=registry,
        orchestrator=orchestrator,
    )
