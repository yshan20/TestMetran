"""In-memory векторное хранилище (numpy cosine similarity + лёгкий лексический сигнал)."""

from __future__ import annotations

import numpy as np

from fin_agent.interfaces import DocumentChunk, EmbedderProtocol, RetrievedChunk
from fin_agent.rag.embedder import lexical_overlap_score


class InMemoryVectorStore:
    """Хранилище чанков в памяти.

    На корпусе из 2 регламентов (~15–20 чанков) внешний векторный сервер избыточен;
    при росте базы знаний реализация заменяется на pgvector/Qdrant через `VectorStoreProtocol`.
    """

    def __init__(self, embedder: EmbedderProtocol, lexical_weight: float = 0.25) -> None:
        self._embedder = embedder
        self._lexical_weight = lexical_weight
        self._chunks: list[DocumentChunk] = []
        self._matrix: np.ndarray | None = None

    @property
    def chunks(self) -> list[DocumentChunk]:
        return list(self._chunks)

    def index(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._matrix = None
            return
        texts = [f"{c.doc_title}\n{c.section}\n{c.text}" for c in self._chunks]
        vectors = np.asarray(self._embedder.embed_documents(texts), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = vectors / norms

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        if not self._chunks or self._matrix is None or not query.strip():
            return []

        q_vec = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm

        dense_scores = self._matrix @ q_vec
        results: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self._chunks):
            dense = float(dense_scores[idx])
            lex = lexical_overlap_score(query, f"{chunk.section} {chunk.text}")
            combined = (1.0 - self._lexical_weight) * dense + self._lexical_weight * lex
            results.append(RetrievedChunk(chunk=chunk, score=round(combined, 4)))

        results.sort(key=lambda item: item.score, reverse=True)
        return results[: max(1, top_k)]
