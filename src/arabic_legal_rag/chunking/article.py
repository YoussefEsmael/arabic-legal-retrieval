"""Structure-aware chunker: one chunk ≈ one legal article or one ruling.

Built on ``segment.py``'s boundary detection, this adds the two size corrections
that raw structural segmentation needs:

*Packing.* Article lengths in this corpus have a long left tail — plenty of
articles are one short sentence ("مادة 12 يعمل بهذا القانون من تاريخ نشره").
Embedding those alone produces vectors dominated by boilerplate, and they crowd
out substantive articles in the top-k. Consecutive short articles sharing a
section are merged until they clear a token floor.

*Splitting.* A few articles run to thousands of tokens. Those are cut at
sentence boundaries, and **every part repeats the article header**, so a citation
is never orphaned from its own article number — the failure mode that makes
fixed-window chunking untrustworthy for legal text in the first place.
"""

from __future__ import annotations

import re
from typing import Iterator

import pandas as pd

from ..arabic import normalize_light
from ..config import ChunkConfig
from .base import Chunk, count_tokens_batch, get_tokenizer, make_chunk_id
from .segment import (
    Segment,
    find_article_candidates,
    find_sub_law_spans,
    segment_document,
    sub_law_at,
    validate_article_sequence,
)

#: Sentence-ish break points. Legal Arabic in this corpus uses " . " liberally
#: as a clause separator, which is exactly what we want to cut on.
_SENTENCE_SPLIT = re.compile(r"(?<=[.؟!])\s+|(?<=؛)\s+")


def _split_long_segment(text: str, max_tokens: int, tok) -> list[str]:
    """Split at sentence boundaries, packing greedily up to ``max_tokens``."""
    sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        return [text]

    lengths = count_tokens_batch(sentences)
    parts: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for sent, n in zip(sentences, lengths):
        if n > max_tokens:
            # A single sentence longer than the budget: fall back to a hard
            # token cut rather than emitting an over-length chunk.
            if buf:
                parts.append(" ".join(buf))
                buf, buf_len = [], 0
            enc = tok(sent, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc["offset_mapping"]
            for i in range(0, len(offs), max_tokens):
                window = offs[i : i + max_tokens]
                parts.append(sent[window[0][0] : window[-1][1]].strip())
            continue

        if buf_len + n > max_tokens and buf:
            parts.append(" ".join(buf))
            buf, buf_len = [], 0
        buf.append(sent)
        buf_len += n

    if buf:
        parts.append(" ".join(buf))
    return [p for p in parts if p.strip()]


def _pack_segments(segments: list[Segment], text: str, cfg: ChunkConfig) -> list[list[Segment]]:
    """Group consecutive short segments that belong together."""
    if not segments:
        return []

    # Cheap proxy for token count during packing; exact counts come later.
    def approx_tokens(seg: Segment) -> int:
        return max(1, seg.length // 3)

    groups: list[list[Segment]] = []
    current: list[Segment] = []
    current_len = 0

    for seg in segments:
        n = approx_tokens(seg)
        compatible = (
            current
            and current[-1].kind == seg.kind
            and current[-1].section_path == seg.section_path
            and current_len + n <= cfg.article_soft_max_tokens
        )
        if current and current_len >= cfg.article_pack_min_tokens:
            compatible = False  # current group is already substantial

        if compatible:
            current.append(seg)
            current_len += n
        else:
            if current:
                groups.append(current)
            current = [seg]
            current_len = n

    if current:
        groups.append(current)
    return groups


def chunk_document_article(
    doc_id: str,
    law_name: str,
    categories: list[str],
    raw_text: str,
    cfg: ChunkConfig,
    tokenizer=None,
) -> list[Chunk]:
    text = normalize_light(raw_text)
    if not text:
        return []

    tok = tokenizer or get_tokenizer()
    segments = segment_document(text)
    if not segments:
        return []

    # Which statute each character offset belongs to, for documents that bundle
    # several separately-numbered laws. Computed once per document.
    sub_laws = find_sub_law_spans(text, validate_article_sequence(find_article_candidates(text)))

    chunks: list[Chunk] = []
    for group in _pack_segments(segments, text, cfg):
        head, tail = group[0], group[-1]
        body = text[head.start : tail.end].strip()
        if len(body) < 30:
            continue

        labels = [s.label for s in group if s.label]
        label = labels[0] if len(labels) == 1 else (
            f"{labels[0]}–{labels[-1]}" if len(labels) > 1 else None
        )

        pieces = _split_long_segment(body, cfg.article_soft_max_tokens, tok)
        token_counts = count_tokens_batch(pieces)
        n_parts = len(pieces)
        cursor = head.start

        for idx, (piece, n_tok) in enumerate(zip(pieces, token_counts), start=1):
            # Repeat the article header on continuation parts so the citation
            # survives the split.
            body_text = piece
            if n_parts > 1 and idx > 1 and label:
                body_text = f"({label} — تابع) {piece}"

            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc_id, cursor, body_text),
                    doc_id=doc_id,
                    law_name=law_name,
                    categories=categories,
                    text=body_text,
                    n_tokens=n_tok,
                    strategy="article",
                    segment_kind=head.kind,
                    article_no=head.article_no,
                    article_label=label,
                    sub_law=sub_law_at(sub_laws, head.start),
                    section_path=list(head.section_path),
                    ruling_ref=head.ruling_ref,
                    char_start=cursor,
                    char_end=min(cursor + len(piece), tail.end),
                    part=(idx, n_parts) if n_parts > 1 else None,
                )
            )
            cursor += len(piece)

    return chunks


def chunk_corpus_article(df: pd.DataFrame, cfg: ChunkConfig) -> Iterator[Chunk]:
    tok = get_tokenizer()
    for row in df.itertuples():
        yield from chunk_document_article(
            row.doc_id,
            row.law_name,
            list(row.categories),
            row.text,
            cfg,
            tokenizer=tok,
        )
