"""Eval-set schema.

A question carries its ground truth as a set of **probe keys**: short normalised
excerpts sampled at even intervals through the gold article's verbatim HF text.
A retrieved chunk counts as hitting the gold if it contains any probe.

Why probes rather than "does the chunk contain the article's opening line":
chunk boundaries fall in different places under different strategies, and an
opening-line test would silently credit whichever strategy happens to start its
chunks where articles start. Sampling probes throughout the article means a
chunk covering the *middle* of the gold article is recognised as a hit by both
strategies, which is the only way the comparison stays fair.

It also buys a finer metric for free: the fraction of an article's probes
covered by the union of the top-k measures whether the retrieved set contains
the *whole* legal provision or a fragment of it — precisely the quantity the
chunking argument is about.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from ..arabic import normalize_aggressive

QuestionType = Literal["retrievable", "out_of_scope", "no_retrieval"]

PROBE_CHARS = 60
N_PROBES = 4


def make_probes(article_text: str, n: int = N_PROBES, width: int = PROBE_CHARS) -> list[str]:
    """Evenly spaced normalised excerpts through an article."""
    norm = normalize_aggressive(article_text)
    if len(norm) <= width:
        return [norm] if norm else []
    span = len(norm) - width
    positions = [round(span * i / max(1, n - 1)) for i in range(n)]
    seen: list[str] = []
    for p in positions:
        probe = norm[p : p + width]
        if probe and probe not in seen:
            seen.append(probe)
    return seen


#: One article heading inside a (possibly packed) label: the number, plus
#: whatever follows it up to the next number.
_ONE_ARTICLE = re.compile(r"(\d+)([^0-9]*)")


def article_key(number: str, suffix: str) -> str:
    """Canonical identity for an article, tolerant of transcription variants.

    ``مكرر`` articles are *separate provisions* from their base number — article
    126 and article 126 مكرر are different law — so that distinction has to
    survive in the key rather than being normalised away.

    But the suffix is spelt inconsistently across editions of the same statute
    (``126 مكررا`` in doc_00001 against ``126 مكرر`` in doc_00177). Keying on the
    literal string treats those as different articles; keying on digits alone
    collapses ``126 مكرر`` into ``126``, which is a different law. Keying on the
    ``مكرر`` stem's presence does neither.
    """
    return f"{number}|{'m' if 'مكرر' in suffix else ''}"


def article_keys(label: str) -> list[str]:
    """Every article an ``article_label`` covers — labels may pack a range."""
    return [article_key(num, suf) for num, suf in _ONE_ARTICLE.findall(label or "")]


def gold_article_key(article_no: str | None) -> str | None:
    """Key for a gold reference's ``article_no``, e.g. ``"126 مكررا"``."""
    m = re.match(r"\s*(\d+)(.*)", str(article_no or ""))
    return article_key(m.group(1), m.group(2)) if m else None


@dataclass
class GoldRef:
    """One passage that a correct retrieval must surface. HF-derived."""

    #: Corpus document the article was anchored to.
    doc_id: str
    #: From HF metadata.
    law_title: str
    article_no: str
    #: Normalised excerpts used for matching.
    probes: list[str] = field(default_factory=list)
    #: Provenance back to the HF seed row.
    seed_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvalQuestion:
    qid: str
    question: str
    question_type: QuestionType
    gold: list[GoldRef] = field(default_factory=list)
    #: What a correct answer must convey — reference for the faithfulness judge.
    answer_gist: str = ""
    legal_domain: str = ""
    #: Free-text note on why this question is in the set (e.g. "tests exact
    #: article-number lookup, dense-retrieval's known weak spot").
    notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict) -> "EvalQuestion":
        gold = [GoldRef(**g) for g in d.get("gold", [])]
        return EvalQuestion(
            qid=d["qid"],
            question=d["question"],
            question_type=d["question_type"],
            gold=gold,
            answer_gist=d.get("answer_gist", ""),
            legal_domain=d.get("legal_domain", ""),
            notes=d.get("notes", ""),
        )


def write_eval_set(questions: list[EvalQuestion], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")


def read_eval_set(path: Path) -> list[EvalQuestion]:
    with path.open("r", encoding="utf-8") as fh:
        return [EvalQuestion.from_dict(json.loads(line)) for line in fh if line.strip()]
