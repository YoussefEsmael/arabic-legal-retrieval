"""Deterministic ranking priors, diagnosed from the ranks-2-5 taxonomy.

Each of the four failure patterns gets its own test, so a regression in one
prior is attributable rather than lost in a combined score check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arabic_legal_rag.editions import EditionInfo, EditionRegistry, rank_family
from arabic_legal_rag.retrieval.priors import (
    DEFAULT_WEIGHTS,
    apply_priors,
    citation_match_score,
    query_article_numbers,
)


@dataclass
class FakeChunk:
    chunk_id: str
    doc_id: str
    law_name: str
    segment_kind: str = "article"
    article_label: str | None = None


def test_query_article_numbers_reads_common_phrasings():
    assert query_article_numbers("طبقا للمادة 71 من القانون") == {"71"}
    assert query_article_numbers("انظر ماده رقم 317") == {"317"}
    assert query_article_numbers("سؤال عام بلا رقم") == set()


def test_citation_match_credits_law_and_article_independently():
    chunk = FakeChunk("c1", "d1", "قانون الإجراءات الجنائية", article_label="مادة 71")
    # names neither
    assert citation_match_score("ما حكم القضية؟", chunk) == 0.0
    # names the law only
    assert citation_match_score("ماذا يقول قانون الإجراءات الجنائية؟", chunk) == 1.0
    # names a matching article number only (law not named)
    assert citation_match_score("ما هي المادة 71؟", chunk) == 1.0
    # names both
    assert citation_match_score(
        "ما تنص عليه المادة 71 من قانون الإجراءات الجنائية؟", chunk
    ) == 2.0


def test_citation_match_does_not_credit_a_different_articles_number():
    """The Constitution-vs-Criminal-Procedure collision this prior targets:
    same number, different law, must not be conflated."""
    constitution = FakeChunk("c1", "d1", "الدستور", article_label="مادة 71")
    proc = FakeChunk("c2", "d2", "قانون الإجراءات الجنائية", article_label="مادة 71")
    q = "ما تنص عليه المادة 71 من قانون الإجراءات الجنائية؟"
    assert citation_match_score(q, proc) == 2.0
    assert citation_match_score(q, constitution) == 1.0  # number matches, law doesn't


def test_apply_priors_reorders_wrong_law_below_named_law():
    query = "ما تنص عليه المادة 71 من قانون الإجراءات الجنائية؟"
    constitution = FakeChunk("c1", "d1", "الدستور", article_label="مادة 71")
    proc = FakeChunk("c2", "d2", "قانون الإجراءات الجنائية", article_label="مادة 71")
    # Constitution ranked ahead pre-prior, as observed in q_003.
    logits = np.array([2.0, 1.8])
    adjusted = apply_priors(query, [constitution, proc], logits,
                            use_edition_currency=False)
    assert adjusted[1] > adjusted[0], "named law+article must overtake the mismatch"


def test_article_kind_prior_favours_statute_over_ruling():
    article = FakeChunk("c1", "d1", "قانون العقوبات", segment_kind="article")
    ruling = FakeChunk("c2", "d2", "قانون العقوبات", segment_kind="ruling")
    logits = np.array([1.0, 1.05])  # ruling narrowly ahead pre-prior
    adjusted = apply_priors("سؤال عام", [article, ruling], logits,
                            use_citation_match=False, use_edition_currency=False)
    assert adjusted[0] > adjusted[1]


def registry():
    return EditionRegistry([
        rank_family("fam_006", "المرافعات", [
            EditionInfo("current_doc", "L", claims_latest=True,
                        amendments=((76, 2007),), variant=1),
            EditionInfo("old_doc", "L", variant=0),
        ]),
    ])


def test_edition_currency_prior_favours_the_amended_text():
    current = FakeChunk("c1", "current_doc", "المرافعات")
    old = FakeChunk("c2", "old_doc", "المرافعات")
    logits = np.array([1.0, 1.0])  # exact tie pre-prior
    adjusted = apply_priors("سؤال", [current, old], logits, registry=registry(),
                            use_citation_match=False, use_article_kind=False)
    assert adjusted[0] > adjusted[1]


def test_edition_currency_prior_is_inert_without_evidence():
    """The Civil Code's co-equal copies must not be nudged either way — there
    is no basis to prefer one."""
    reg = EditionRegistry([
        rank_family("fam_008", "المدني", [
            EditionInfo("d1", "L", variant=0),
            EditionInfo("d2", "L", variant=1),
        ]),
    ])
    a, b = FakeChunk("c1", "d1", "المدني"), FakeChunk("c2", "d2", "المدني")
    logits = np.array([1.0, 1.0])
    adjusted = apply_priors("سؤال", [a, b], logits, registry=reg,
                            use_citation_match=False, use_article_kind=False)
    assert adjusted[0] == adjusted[1] == 1.0


def test_apply_priors_never_mutates_input_logits():
    chunk = FakeChunk("c1", "d1", "قانون العقوبات")
    logits = np.array([1.0])
    original = logits.copy()
    apply_priors("سؤال", [chunk], logits)
    assert np.array_equal(logits, original)


def test_priors_all_disabled_is_a_no_op():
    chunk = FakeChunk("c1", "d1", "قانون العقوبات", article_label="مادة 5")
    logits = np.array([1.23])
    adjusted = apply_priors(
        "المادة 5 من قانون العقوبات", [chunk], logits, registry=registry(),
        use_citation_match=False, use_article_kind=False, use_edition_currency=False,
    )
    assert adjusted[0] == 1.23


def test_default_weights_are_documented_and_finite():
    for f in ("citation_match", "article_kind", "edition_currency",
              "edition_superseded_penalty"):
        v = getattr(DEFAULT_WEIGHTS, f)
        assert v > 0
