"""Baseline chunker: fixed-size token windows with overlap.

This is the default that every RAG tutorial ships, and it is here to be beaten,
not to be strawmanned. It gets the same normalisation, the same context header,
the same metadata and the same downstream pipeline as the article chunker — the
*only* difference between the baseline and improved runs is where the cuts fall.
An unfair baseline would make the eval delta meaningless.
"""

from __future__ import annotations

from typing import Iterator

import pandas as pd

from ..arabic import normalize_light
from ..config import ChunkConfig
from .base import Chunk, get_tokenizer, make_chunk_id


def chunk_document_fixed(
    doc_id: str,
    law_name: str,
    categories: list[str],
    text: str,
    cfg: ChunkConfig,
    tokenizer=None,
) -> list[Chunk]:
    text = normalize_light(text)
    if not text:
        return []

    tok = tokenizer or get_tokenizer()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if not ids:
        return []

    stride = max(1, cfg.max_tokens - cfg.overlap_tokens)
    windows = [(i, min(i + cfg.max_tokens, len(ids))) for i in range(0, len(ids), stride)]
    # Drop a trailing window fully covered by its predecessor's overlap.
    if len(windows) > 1 and windows[-1][1] == windows[-2][1]:
        windows.pop()

    chunks: list[Chunk] = []
    total = len(windows)
    for i, (a, b) in enumerate(windows):
        char_start = offsets[a][0]
        char_end = offsets[b - 1][1]
        piece = text[char_start:char_end].strip()
        if len(piece) < 30:
            continue
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(doc_id, char_start, piece),
                doc_id=doc_id,
                law_name=law_name,
                categories=categories,
                text=piece,
                n_tokens=b - a,
                strategy="fixed",
                segment_kind="window",
                section_path=[],
                char_start=char_start,
                char_end=char_end,
                part=(i + 1, total),
            )
        )
    return chunks


def chunk_corpus_fixed(df: pd.DataFrame, cfg: ChunkConfig) -> Iterator[Chunk]:
    tok = get_tokenizer()
    for row in df.itertuples():
        yield from chunk_document_fixed(
            row.doc_id,
            row.law_name,
            list(row.categories),
            row.text,
            cfg,
            tokenizer=tok,
        )
