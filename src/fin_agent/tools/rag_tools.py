"""RAG-инструмент поиска по внутренним регламентам (docs/)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fin_agent.interfaces import ToolExecutionResult, VectorStoreProtocol
from fin_agent.tools.base import BaseTool


class SearchRegulationsArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        max_length=300,
        description="Поисковый запрос по регламентам и учётной политике",
    )
    top_k: int = Field(default=4, ge=1, le=8, description="Количество возвращаемых фрагментов")


class SearchRegulationsTool(BaseTool):
    name = "search_regulations"
    description = (
        "Поиск по внутренним регламентам финансовой службы (docs/reglament_debitor.md и "
        "docs/uchet_politika.md): стадии работы с просроченной ДЗ, формирование резерва "
        "по сомнительным долгам, НДС, метод начисления, KPI, сроки хранения документов."
    )
    args_schema = SearchRegulationsArgs

    def __init__(self, store: VectorStoreProtocol, default_top_k: int = 4) -> None:
        self._store = store
        self._default_top_k = default_top_k

    def execute(self, args: SearchRegulationsArgs) -> ToolExecutionResult:
        top_k = args.top_k or self._default_top_k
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
