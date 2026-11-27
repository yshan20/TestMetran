"""Автотесты автономного RAG-слоя: чанкинг, поиск и верификация дословных цитат."""

from __future__ import annotations

from pathlib import Path

from fin_agent.rag.chunker import load_markdown_chunks
from fin_agent.rag.embedder import LexicalEmbedder
from fin_agent.rag.store import InMemoryVectorStore
from fin_agent.rag.verifier import QuoteVerifier

DOCS_DIR = Path("docs")


def test_markdown_chunking_preserves_sections() -> None:
    chunks = load_markdown_chunks(DOCS_DIR)
    assert len(chunks) >= 12
    sections = [c.section for c in chunks]
    assert any("Стадия 3" in s for s in sections)
    assert any("Резерв по сомнительным долгам" in s for s in sections)


def test_rag_finds_45_days_stage_and_reserve_policy() -> None:
    chunks = load_markdown_chunks(DOCS_DIR)
    store = InMemoryVectorStore(embedder=LexicalEmbedder())
    store.index(chunks)

    hits_45 = store.search("Что делать при просрочке дебиторки 45 дней?", top_k=3)
    assert hits_45
    assert any("Стадия 3" in h.chunk.section for h in hits_45)

    hits_reserve = store.search("Как формируется резерв по сомнительным долгам?", top_k=3)
    assert hits_reserve
    assert any(
        h.chunk.file == "docs/uchet_politika.md" and "Резерв" in h.chunk.section
        for h in hits_reserve
    )


def test_quote_verifier_accepts_verbatim_and_rejects_fabricated() -> None:
    chunks = load_markdown_chunks(DOCS_DIR)
    verifier = QuoteVerifier()

    valid = verifier.verify(
        quote=(
            "При просрочке от 45 дней задолженность включается в расчёт "
            "резерва по сомнительным долгам"
        ),
        allowed_chunks=chunks,
        preferred_file="docs/reglament_debitor.md",
    )
    assert valid is not None
    assert valid.file == "docs/reglament_debitor.md"
    assert "Стадия 3" in valid.section

    fabricated = verifier.verify(
        quote="При просрочке 45 дней бухгалтер немедленно списывает долг в убыток 100%",
        allowed_chunks=chunks,
    )
    assert fabricated is None
