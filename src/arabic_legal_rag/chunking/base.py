"""Shared chunk schema and tokenizer.

Both chunking strategies emit the *same* schema so the indexing, retrieval and
eval layers are strategy-agnostic — swapping the chunker is a config change, not
a code change. That is what makes the baseline-vs-improved comparison honest:
nothing downstream differs between the two runs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

from .. import config as C


@dataclass
class Chunk:
    """One retrievable unit."""

    chunk_id: str
    doc_id: str
    law_name: str
    categories: list[str]
    text: str
    n_tokens: int
    strategy: str
    #: ``article`` | ``ruling`` | ``preamble`` | ``window`` — what produced it.
    segment_kind: str
    #: "5" or "5 مكرر" for article segments, else None.
    article_no: str | None = None
    #: Human-readable heading as it appeared, e.g. "مادة 5 مكرر".
    article_label: str | None = None
    #: Which statute inside a compilation document this belongs to, e.g.
    #: "قانون رقم 77 لسنة 1943". Many corpus documents bundle several separately
    #: numbered laws (``doc_00000`` holds 18), so ``law_name`` + ``article_no``
    #: is *not* a unique key — 14.1% of citations pointed at more than one text
    #: before this field existed. See ``segment.find_sub_law_spans``.
    sub_law: str | None = None
    #: Enclosing hierarchy at this point, e.g. ["الباب الاول", "الفصل الثاني"].
    section_path: list[str] = field(default_factory=list)
    #: "الطعن رقم 1764 لسنة 51" for ruling segments.
    ruling_ref: str | None = None
    #: Character offsets into the source document — makes every chunk auditable.
    char_start: int = 0
    char_end: int = 0
    #: Set when one long segment was split; ``(i, n)``.
    part: tuple[int, int] | None = None

    def citation(self) -> str:
        """Short human-facing source label, used in generated answers.

        ``sub_law`` sits immediately after the document title because it is what
        makes the citation identify one provision rather than several: without
        it, five different "مادة 1"s inside the personal-status compilation all
        cite identically.
        """
        bits = [self.law_name]
        if self.sub_law:
            bits.append(self.sub_law)
        if self.section_path:
            bits.append(" › ".join(self.section_path))
        if self.article_label:
            bits.append(self.article_label)
        elif self.ruling_ref:
            bits.append(self.ruling_ref)
        if self.part and self.part[1] > 1:
            bits.append(f"جزء {self.part[0]}/{self.part[1]}")
        return " — ".join(b for b in bits if b)

    def context_header(self, *, contextual: bool = False) -> str:
        """Prefix prepended to the text before embedding.

        Retrieval queries name the law ("ما تنص عليه قوانين الأحوال الشخصية…"),
        but a mid-document article body often never repeats its own law name.
        Prepending the provenance closes that lexical gap for both arms of the
        hybrid retriever.

        With ``contextual=True`` the prefix also carries genre and subject —
        see ``chunking/context.py`` for why those two fields and not an
        LLM-written blurb.
        """
        if not contextual:
            return f"[{self.citation()}]"
        from .context import context_prefix

        return context_prefix(
            self.citation(), self.segment_kind, self.categories, self.law_name
        )

    def embed_text(self, *, contextual: bool = False) -> str:
        return f"{self.context_header(contextual=contextual)}\n{self.text}"

    def to_json(self) -> str:
        d = asdict(self)
        if d["part"] is not None:
            d["part"] = list(d["part"])
        return json.dumps(d, ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "Chunk":
        d = dict(d)
        if d.get("part") is not None:
            d["part"] = tuple(d["part"])
        d["categories"] = list(d.get("categories") or [])
        d["section_path"] = list(d.get("section_path") or [])
        return Chunk(**d)


def make_chunk_id(doc_id: str, char_start: int, text: str) -> str:
    """Stable id: same document + same span + same text -> same id.

    Stability matters because the eval set stores ground-truth chunk ids; a
    re-run of the chunker must not invalidate hand-written labels.
    """
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{doc_id}:{char_start:07d}:{h}"


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------


@lru_cache(maxsize=2)
def get_tokenizer(model_name: str = C.EMBED_MODEL):
    """The *embedder's own* tokenizer.

    Chunk budgets are expressed in bge-m3 tokens rather than characters or
    words, because the thing that actually truncates is the embedding model's
    context window. Counting anything else is counting the wrong unit.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def count_tokens(text: str, model_name: str = C.EMBED_MODEL) -> int:
    return len(get_tokenizer(model_name).encode(text, add_special_tokens=False))


def count_tokens_batch(texts: list[str], model_name: str = C.EMBED_MODEL) -> list[int]:
    tok = get_tokenizer(model_name)
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    return [len(ids) for ids in enc]


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------


def write_chunks(chunks: Iterable[Chunk], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.to_json() + "\n")
            n += 1
    return n


def read_chunks(path: Path) -> list[Chunk]:
    with path.open("r", encoding="utf-8") as fh:
        return [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]


def iter_chunks(path: Path) -> Iterator[Chunk]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield Chunk.from_dict(json.loads(line))
