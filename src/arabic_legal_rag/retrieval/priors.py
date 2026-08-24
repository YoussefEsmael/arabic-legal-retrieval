"""Deterministic score adjustments, applied on top of the cross-encoder logit.

Diagnosed from the 54 questions where gold landed at ranks 2-5 despite the
cross-encoder already seeing ``[law name, article N]`` prepended to every
candidate (see ``embed_text``). It has the information; it doesn't reliably use
it. Three concrete, recurring patterns in what outranked gold:

    37.0%  a different law, often sharing the same article *number*
           (Constitution art. 71 beating Criminal Procedure art. 71)
    29.6%  the same law, an adjacent or otherwise wrong article
    22.2%  a court ruling or preamble segment outranking a statute article
    11.1%  the same article, a superseded edition

These are not retrieval failures — recall@10 is 0.944, so the right chunk is
already in the pool nearly every time. They are ranking failures a general
cross-encoder has no special reason to get right, and each has a cheap,
auditable, GPU-free signal:

    citation_match   does the query name this chunk's law and/or article
                      number? Attacks the cross-law collision directly.
    article_prior    prefer statute text over rulings/preambles, since the
                      eval's gold is a statute article in 181/197 cases.
    edition_currency  prefer the edition the corpus says is in force, over a
                      known-superseded one (see ``editions.py``).

Each is additive on the *raw logit*, small relative to the ~13-point spread
between a strong and weak match observed in smoke tests, and independently
switchable so the eval can attribute the gain to each rather than a bundled
"tuning" delta that cannot be attributed to anything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..arabic import normalize_aggressive
from ..chunking.base import Chunk

#: "مادة 71", "الماده رقم 71", "المادة 71" — the article-number markers seen in
#: both the corpus and hand-written eval questions.
_ARTICLE_REF = re.compile(r"(?:الماده|ماده|مادة|المادة)\s*(?:رقم\s*)?(\d+)")

#: Arabic content words this short are almost never law-identifying (رقم, في,
#: قانون itself) and matching on them would credit coincidence, not identity.
_MIN_LAW_WORD_LEN = 4


@dataclass(frozen=True)
class PriorWeights:
    citation_match: float = 1.5
    article_kind: float = 0.5
    edition_currency: float = 1.0
    edition_superseded_penalty: float = 1.0


DEFAULT_WEIGHTS = PriorWeights()


def query_article_numbers(query: str) -> set[str]:
    """Article numbers the query names explicitly, if any."""
    return set(_ARTICLE_REF.findall(normalize_aggressive(query)))


def _law_words(law_name: str) -> set[str]:
    return {
        w for w in normalize_aggressive(law_name).split()
        if len(w) >= _MIN_LAW_WORD_LEN
    }


def citation_match_score(query: str, chunk: Chunk) -> float:
    """1.0 if the query names this chunk's law; +1.0 more if it also names
    this chunk's article number. 0.0 if it names neither.

    Deliberately not "any overlap = full credit": naming the law is separate
    evidence from naming the number, and a query that gets both right about a
    *different* chunk's citation should not accidentally credit this one.
    """
    norm_q = normalize_aggressive(query)
    law_hit = any(w in norm_q for w in _law_words(chunk.law_name))
    q_nums = query_article_numbers(query)
    chunk_nums = set(re.findall(r"\d+", chunk.article_label or ""))
    article_hit = bool(q_nums and chunk_nums and q_nums & chunk_nums)
    return (1.0 if law_hit else 0.0) + (1.0 if article_hit else 0.0)


def apply_priors(
    query: str,
    chunks: list[Chunk],
    logits: np.ndarray,
    *,
    weights: PriorWeights = DEFAULT_WEIGHTS,
    registry=None,  # EditionRegistry | None
    use_citation_match: bool = True,
    use_article_kind: bool = True,
    use_edition_currency: bool = True,
) -> np.ndarray:
    """Return adjusted logits, same shape as ``logits``. Never mutates the input.

    Order matches ``chunks``, one per candidate. Each prior is independently
    switchable so an ablation can attribute the total delta to a specific cause
    rather than a single bundled "tuning" number.
    """
    adjusted = np.array(logits, dtype=np.float64, copy=True)

    for i, chunk in enumerate(chunks):
        if use_citation_match:
            adjusted[i] += weights.citation_match * citation_match_score(query, chunk)

        if use_article_kind and chunk.segment_kind == "article":
            adjusted[i] += weights.article_kind

        if use_edition_currency and registry is not None:
            fam = registry.family_of(chunk.doc_id)
            if fam is not None and fam.ranked:
                if fam.is_current(chunk.doc_id):
                    adjusted[i] += weights.edition_currency
                else:
                    adjusted[i] -= weights.edition_superseded_penalty

    return adjusted
