"""Структурный Markdown-чанкинг по заголовкам ### / #### без разрыва списков и таблиц."""

from __future__ import annotations

import re
from pathlib import Path

from fin_agent.interfaces import DocumentChunk

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def chunk_markdown_file(path: Path, display_path: str | None = None) -> list[DocumentChunk]:
    """Разбивает один Markdown-файл на смысловые чанки по заголовкам ### и ####."""
    raw = path.read_text(encoding="utf-8")
    file_label = display_path or f"docs/{path.name}"

    doc_title = path.stem
    current_h3: str | None = None
    current_h4: str | None = None
    buffer: list[str] = []
    chunks: list[DocumentChunk] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if not text:
            return
        if current_h3 and current_h4:
            section = f"{current_h3} / {current_h4}"
        elif current_h4:
            section = current_h4
        elif current_h3:
            section = current_h3
        else:
            section = "Общие сведения"
        chunk_id = f"{path.stem}#{len(chunks) + 1}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                file=file_label,
                doc_title=doc_title,
                section=section,
                text=text,
            )
        )

    for line in raw.splitlines():
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            if level == 1:
                doc_title = title
                buffer.append(line)
                continue
            if level == 2:
                buffer.append(line)
                continue
            if level == 3:
                flush()
                buffer = [line]
                current_h3 = title
                current_h4 = None
                continue
            if level == 4:
                flush()
                buffer = [line]
                current_h4 = title
                continue
        buffer.append(line)

    flush()
    return chunks


def load_markdown_chunks(docs_dir: Path) -> list[DocumentChunk]:
    """Загружает и чанкует все `.md` файлы в директории `docs_dir`."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Не найдена директория регламентов: {docs_dir}")
    chunks: list[DocumentChunk] = []
    for md_path in sorted(docs_dir.glob("*.md")):
        chunks.extend(chunk_markdown_file(md_path, display_path=f"docs/{md_path.name}"))
    return chunks
