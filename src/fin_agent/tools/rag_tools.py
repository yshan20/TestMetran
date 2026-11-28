"""RAG-инструмент поиска по внутренним регламентам (docs/)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from fin_agent.interfaces import ToolExecutionResult, VectorStoreProtocol
from fin_agent.tools.base import BaseTool


class SearchRegulationsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=300, description="Запрос по регламентам")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=8,
        description="Число фрагментов (если не указано — используется RAG_TOP_K из конфигурации)",
    )


class SearchRegulationsTool(BaseTool):
    name = "search_regulations"
    description = (
        "Поиск по регламентам (docs/reglament_debitor.md, docs/uchet_politika.md): "
        "стадии просрочки, резерв по сомнительным долгам, НДС, KPI, документооборот."
    )
    args_schema = SearchRegulationsArgs

    def __init__(self, store: VectorStoreProtocol, default_top_k: int = 3) -> None:
        self._store = store
        self._default_top_k = default_top_k

    def execute(self, args: SearchRegulationsArgs) -> ToolExecutionResult:
        top_k = args.top_k if args.top_k is not None else self._default_top_k
        hits = self._store.search(args.query, top_k=top_k)
        chunks_payload = [
            {
                "chunk_id": h.chunk.chunk_id,
                "file": h.chunk.file,
                "section": h.chunk.section,
                "score": h.score,
                "text": h.chunk.text,
            }
            for h in hits
        ]
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            has_data=len(hits) > 0,
            payload={
                "query": args.query,
                "chunks": chunks_payload,
            },
        )
