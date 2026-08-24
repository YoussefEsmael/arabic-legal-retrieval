"""Chunking strategies. Dispatch on ``ChunkConfig.strategy``."""

from __future__ import annotations

from typing import Iterator

import pandas as pd

from ..config import ChunkConfig
from .article import chunk_corpus_article, chunk_document_article
from .base import Chunk, count_tokens, iter_chunks, read_chunks, write_chunks
from .fixed import chunk_corpus_fixed, chunk_document_fixed
from .segment import Segment, segment_document

__all__ = [
    "Chunk",
    "Segment",
    "build_chunks",
    "chunk_corpus_article",
    "chunk_corpus_fixed",
    "chunk_document_article",
    "chunk_document_fixed",
    "count_tokens",
    "iter_chunks",
    "read_chunks",
    "segment_document",
    "write_chunks",
]


def build_chunks(df: pd.DataFrame, cfg: ChunkConfig) -> Iterator[Chunk]:
    if cfg.strategy == "fixed":
        return chunk_corpus_fixed(df, cfg)
    if cfg.strategy == "article":
        return chunk_corpus_article(df, cfg)
    raise ValueError(f"unknown chunk strategy: {cfg.strategy!r}")
