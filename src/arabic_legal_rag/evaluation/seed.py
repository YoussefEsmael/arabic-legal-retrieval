"""Ground-truth seeding — anchored on Hugging Face data, not on our own output.

The rule this module enforces: **the eval set's notion of "correct" comes from
upstream data, never from anything this project built.** If gold labels were
derived from our own chunker, the eval would be grading its own homework — a
chunk boundary drawn in the wrong place would move both the prediction and the
target, and the recall number would say nothing.

So a gold label is assembled as:

1. ``fr3on/eg-legal-instruction-following`` supplies, per row, the metadata
   ``{article_number, document_title, legal_domain}`` and — critically — an
   ``input`` field containing the **verbatim text of that article**.
2. That verbatim text is located inside ``dataflare/egypt-legal-corpus`` by
   normalised substring search, yielding a document id and character span.
3. The gold label is that located span. It exists independently of chunk size,
   chunk boundaries, embedding model and retrieval mode, so every configuration
   is scored against exactly the same target.

Measured anchoring rate on a 120-article sample: **99.2%**, so this is a
near-lossless bridge between the two datasets rather than a lossy heuristic.

Note the seed dataset itself is *not* usable as questions: its ``instruction``
field is one of four fixed templates and its ``output`` mechanically restates
the input. It is a source of verified article text, nothing more.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .. import config as C
from ..arabic import normalize_aggressive

#: How many leading normalised characters of an article are used as the search
#: key. Long enough to be unique across a 36M-character corpus, short enough to
#: survive the punctuation and spacing differences between the two datasets.
ANCHOR_KEY_CHARS = 80

#: Minimum article length worth seeding a question from. Very short articles
#: ("مادة 12 ملغاة") carry no answerable content.
MIN_SEED_CHARS = 200


@dataclass
class SeedArticle:
    """A verbatim article from the HF instruction dataset, anchored in the corpus."""

    seed_id: str
    #: From HF metadata — the canonical law title.
    law_title: str
    #: From HF metadata — the canonical article number.
    article_no: str
    legal_domain: str
    #: Verbatim article text as shipped by HF.
    article_text: str
    #: Where it was found in the corpus.
    doc_id: str | None = None
    corpus_law_name: str | None = None
    char_start: int | None = None
    char_end: int | None = None

    @property
    def anchored(self) -> bool:
        return self.doc_id is not None

    @property
    def anchor_key(self) -> str:
        """Normalised key used to test whether a retrieved chunk contains this article."""
        return normalize_aggressive(self.article_text)[:ANCHOR_KEY_CHARS]

    def to_dict(self) -> dict:
        return asdict(self)


class CorpusIndex:
    """Flattened normalised corpus supporting fast substring anchoring.

    All documents are concatenated into a single normalised string with
    separators, so locating an article is one C-level ``str.find`` over ~36MB
    rather than 2,434 interpreted ones. Offsets map back to the source document.
    """

    SEP = "\n\x00\n"

    def __init__(self, corpus: pd.DataFrame) -> None:
        self.doc_ids: list[str] = corpus["doc_id"].tolist()
        self.law_names: list[str] = corpus["law_name"].tolist()
        parts: list[str] = []
        self.starts: list[int] = []
        cursor = 0
        for text in corpus["text"].fillna(""):
            norm = normalize_aggressive(text)
            self.starts.append(cursor)
            parts.append(norm)
            cursor += len(norm) + len(self.SEP)
        self.blob = self.SEP.join(parts)

    def locate(self, key: str) -> tuple[str, str, int] | None:
        """Return ``(doc_id, law_name, offset_within_doc)`` for a normalised key."""
        if not key:
            return None
        pos = self.blob.find(key)
        if pos == -1:
            return None
        # Binary search for the document containing this offset.
        lo, hi = 0, len(self.starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return self.doc_ids[lo], self.law_names[lo], pos - self.starts[lo]


def extract_seeds(instruct: pd.DataFrame) -> list[SeedArticle]:
    """Pull distinct, usable articles out of the HF instruction dataset."""
    df = instruct.copy()
    meta = df["metadata"]
    df["law_title"] = meta.map(lambda m: (m or {}).get("document_title", ""))
    df["article_no"] = meta.map(lambda m: (m or {}).get("article_number", ""))
    df["legal_domain"] = meta.map(lambda m: (m or {}).get("legal_domain", ""))
    df["input"] = df["input"].fillna("")

    # ``article_number`` is deliberately *not* required. The penal-code rows ship
    # it blank, and demanding it silently collapsed the seed pool to a single
    # law (243 articles from قانون الإجراءات الجنائية) — an eval set covering one
    # statute. Dropping the requirement recovers ~270 penal-code articles and a
    # second legal domain. The article number is metadata for citation display;
    # the gold label itself is the located text span, which does not need it.
    usable = df[
        (df["input"].str.len() >= MIN_SEED_CHARS)
        & (df["law_title"] != "Unknown Document")
        & (df["law_title"].str.len() > 0)
    ].drop_duplicates(subset=["input"])

    return [
        SeedArticle(
            seed_id=f"seed_{i:04d}",
            law_title=row.law_title,
            article_no=str(row.article_no),
            legal_domain=row.legal_domain,
            article_text=row.input.strip(),
        )
        for i, row in enumerate(usable.itertuples())
    ]


def anchor_seeds(seeds: list[SeedArticle], corpus: pd.DataFrame) -> list[SeedArticle]:
    """Locate each seed article inside the corpus. Mutates and returns ``seeds``."""
    index = CorpusIndex(corpus)
    for seed in seeds:
        found = index.locate(seed.anchor_key)
        if found is None:
            continue
        doc_id, law_name, offset = found
        seed.doc_id = doc_id
        seed.corpus_law_name = law_name
        seed.char_start = offset
        seed.char_end = offset + len(normalize_aggressive(seed.article_text))
    return seeds


def build_seed_bank(force: bool = False) -> list[SeedArticle]:
    """Extract + anchor, cached to ``data/eval/seed_bank.jsonl``."""
    path = C.EVAL_DIR / "seed_bank.jsonl"
    if path.exists() and not force:
        return [
            SeedArticle(**json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    from ..ingest import load_corpus, load_instructions

    seeds = extract_seeds(load_instructions())
    seeds = anchor_seeds(seeds, load_corpus())
    write_seeds(seeds, path)
    return seeds


def write_seeds(seeds: list[SeedArticle], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in seeds:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
