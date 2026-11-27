"""Детерминированная верификация дословных цитат из регламентов.

Исключает стоп-фактор «выдуманные источники/цитаты» и обрыв цитаты посреди пункта/ставки:
подтверждённая цитата расширяется до полного дословного пункта/строки в исходном чанке.
"""

from __future__ import annotations

import re

from fin_agent.interfaces import DocumentChunk
from fin_agent.schemas import DocumentSource

WHITESPACE_RE = re.compile(r"\s+")
MD_DECOR_RE = re.compile(r"[*_`]+")
HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+.*$")
BULLET_START_RE = re.compile(r"^(?:[-*]\s+|\d+(?:\.\d+)*\.\s+|\|)")


def _normalize_ws(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def _strip_md(text: str) -> str:
    return _normalize_ws(MD_DECOR_RE.sub("", text))


def _split_chunk_blocks(chunk_text: str) -> list[str]:
    """Разбивает чанк на логические дословные блоки (буллеты, пункты, строки таблиц, абзацы)."""
    blocks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            joined = _normalize_ws(" ".join(current))
            if joined:
                blocks.append(joined)
            current.clear()

    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line:
            flush()
            continue
        if HEADING_PREFIX_RE.match(line):
            flush()
            continue
        if line.startswith("|"):
            flush()
            if not set(line.replace("|", "").replace("-", "").strip()):
                continue
            blocks.append(_normalize_ws(line))
            continue
        if BULLET_START_RE.match(line):
            flush()
            current.append(line.lstrip("-* ").strip() if line.startswith(("- ", "* ")) else line)
            continue
        current.append(line)

    flush()
    return blocks


def _expand_to_complete_block(matched_slice: str, chunk: DocumentChunk, plain: bool) -> str:
    """Если цитата обрывает один пункт/буллет, возвращает весь этот дословный пункт целиком."""
    needle = (_strip_md(matched_slice) if plain else _normalize_ws(matched_slice)).casefold()
    for block in _split_chunk_blocks(chunk.text):
        block_cmp = _strip_md(block) if plain else _normalize_ws(block)
        if needle in block_cmp.casefold():
            return _strip_md(block)
    return _strip_md(matched_slice) if plain else _normalize_ws(matched_slice)


class QuoteVerifier:
    """Проверяет, что цитата реально присутствует в найденных чанках документов."""

    def verify(
        self,
        quote: str,
        allowed_chunks: list[DocumentChunk],
        preferred_file: str | None = None,
    ) -> DocumentSource | None:
        cleaned = _normalize_ws(quote)
        if len(cleaned) < 8:
            return None

        ordered = sorted(
            allowed_chunks,
            key=lambda c: 0 if (preferred_file and c.file == preferred_file) else 1,
        )

        # 1. Точное вхождение с нормализацией пробелов и переносов строк
        cleaned_lower = cleaned.casefold()
        for chunk in ordered:
            chunk_norm = _normalize_ws(chunk.text)
            pos = chunk_norm.casefold().find(cleaned_lower)
            if pos != -1:
                exact_slice = chunk_norm[pos : pos + len(cleaned)]
                expanded = _expand_to_complete_block(exact_slice, chunk, plain=False)
                return DocumentSource(
                    file=chunk.file,
                    section=chunk.section,
                    quote=expanded,
                )

        # 2. Вхождение без markdown-разметки (**жирный** и т.п.)
        cleaned_plain = _strip_md(cleaned).casefold()
        if len(cleaned_plain) >= 8:
            for chunk in ordered:
                chunk_plain = _strip_md(chunk.text)
                pos = chunk_plain.casefold().find(cleaned_plain)
                if pos != -1:
                    exact_slice = chunk_plain[pos : pos + len(cleaned_plain)]
                    expanded = _expand_to_complete_block(exact_slice, chunk, plain=True)
                    return DocumentSource(
                        file=chunk.file,
                        section=chunk.section,
                        quote=expanded,
                    )

        return None
