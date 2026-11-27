"""Автономные локальные эмбеддеры (ONNX CPU через fastembed и облегчённый lexical)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Literal

import numpy as np

from fin_agent.interfaces import EmbedderProtocol

TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def tokenize_ru(text: str) -> list[str]:
    return [tok.casefold() for tok in TOKEN_RE.findall(text)]


class FastEmbedEmbedder:
    """Локальные эмбеддинги на CPU через ONNX Runtime (`fastembed`), без GPU и внешних API."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        from fastembed import TextEmbedding

        self._model_name = model_name
        self._is_e5 = "e5" in model_name.casefold()
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prepared = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        return [vec.tolist() for vec in self._model.embed(prepared)]

    def embed_query(self, text: str) -> list[float]:
        prepared = f"query: {text}" if self._is_e5 else text
        vec = next(iter(self._model.embed([prepared])))
        return vec.tolist()


class LexicalEmbedder:
    """Детерминированный локальный эмбеддер на хешированных словах и символьных n-граммах.

    Не требует скачивания весов — удобен для unit-тестов и мгновенного оффлайн-запуска.
    """

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    def _vectorize(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = tokenize_ru(text)
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 4:
                features.append(f"p:{tok[:4]}")
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i:i + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 2.0 if feat.startswith("w:") else 1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectorize(text)


def create_embedder(
    provider: Literal["fastembed", "lexical"],
    model_name: str,
) -> EmbedderProtocol:
    if provider == "fastembed":
        return FastEmbedEmbedder(model_name=model_name)
    return LexicalEmbedder()


def lexical_overlap_score(query: str, text: str) -> float:
    """Лёгкий лексический сигнал (пересечение стемов/чисел) для точных терминов и цифр."""
    q_tokens = tokenize_ru(query)
    if not q_tokens:
        return 0.0
    t_tokens = set(tokenize_ru(text))
    t_stems = {t[:5] for t in t_tokens if len(t) >= 4}
    hits = 0.0
    for q in q_tokens:
        if q in t_tokens:
            hits += 1.5 if q.isdigit() else 1.0
        elif len(q) >= 4 and q[:5] in t_stems:
            hits += 0.7
    return min(1.0, hits / math.sqrt(len(q_tokens) * 2.0))
