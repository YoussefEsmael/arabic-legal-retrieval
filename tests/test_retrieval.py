"""BM25 correctness and RRF fusion behaviour."""

import numpy as np
import pytest

from arabic_legal_rag.indexing.sparse import build_bm25
from arabic_legal_rag.retrieval.fusion import reciprocal_rank_fusion

DOCS = [
    "مادة 1 تجب النفقة للزوجة علي زوجها من تاريخ العقد الصحيح .",
    "مادة 2 المطلقة التي تستحق النفقة تعتبر نفقتها دينا من تاريخ الطلاق .",
    "مادة 3 يعاقب بالحبس كل من ارتكب جريمة السرقة المنصوص عليها في القانون .",
    "تلغي المواد 3 و 7 من القانون رقم 25 لسنة 1920 وتحل محلها احكام جديدة .",
]
IDS = [f"c{i}" for i in range(len(DOCS))]


@pytest.fixture(scope="module")
def bm25():
    return build_bm25(DOCS, IDS)


def test_lexical_match_ranks_first(bm25):
    top = bm25.search("النفقة للزوجة", k=2)
    assert top and top[0][0] in (0, 1)


def test_exact_number_query_finds_the_right_document(bm25):
    """BM25's reason for being in the hybrid at all."""
    top = bm25.search("القانون رقم 25 لسنة 1920", k=1)
    assert top[0][0] == 3


def test_arabic_indic_digits_match_western(bm25):
    western = bm25.search("قانون رقم 25 لسنة 1920", k=1)
    indic = bm25.search("قانون رقم ٢٥ لسنة ١٩٢٠", k=1)
    assert western[0][0] == indic[0][0] == 3


def test_orthographic_variants_match(bm25):
    assert bm25.search("علي زوجها", k=1)[0][0] == bm25.search("على زوجها", k=1)[0][0]


def test_unknown_terms_score_zero(bm25):
    assert bm25.search("كلمةغيرموجودةاطلاقا", k=5) == []


def test_scores_are_finite_and_nonnegative(bm25):
    scores = bm25.score("النفقة الطلاق السرقة")
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0)
    assert len(scores) == len(DOCS)


def test_rarer_term_outweighs_common_one(bm25):
    """idf must actually discriminate."""
    common = bm25.score("مادة")
    rare = bm25.score("السرقة")
    assert rare.max() > common.max()


def test_bm25_roundtrips_through_disk(bm25, tmp_path):
    from arabic_legal_rag.indexing.sparse import BM25Index

    bm25.save(tmp_path)
    reloaded = BM25Index.load(tmp_path, IDS)
    assert np.allclose(reloaded.score("النفقة"), bm25.score("النفقة"))


# --------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------


def test_rrf_rewards_agreement_between_arms():
    """A document both arms rank highly must beat one only a single arm likes."""
    fused = reciprocal_rank_fusion(
        {
            "dense": [(10, 0.9), (20, 0.8), (30, 0.7)],
            "bm25": [(30, 5.0), (10, 4.0), (40, 3.0)],
        },
        k=60,
    )
    assert fused[0][0] in (10, 30)
    ranked = [pos for pos, _, _ in fused]
    assert ranked.index(10) < ranked.index(20)


def test_rrf_ignores_score_magnitude():
    """Fusing ranks, not scores — a huge BM25 score must not dominate."""
    small = reciprocal_rank_fusion(
        {"a": [(1, 0.01), (2, 0.005)], "b": [(2, 0.02), (1, 0.01)]}
    )
    huge = reciprocal_rank_fusion(
        {"a": [(1, 1000.0), (2, 500.0)], "b": [(2, 2000.0), (1, 1000.0)]}
    )
    assert [p for p, _, _ in small] == [p for p, _, _ in huge]


def test_rrf_reports_per_arm_ranks():
    """Explainability: a result must be able to say where it came from."""
    fused = reciprocal_rank_fusion({"dense": [(7, 0.5)], "bm25": [(7, 2.0), (8, 1.0)]})
    ranks = dict((pos, r) for pos, _, r in fused)
    assert ranks[7] == {"dense": 1, "bm25": 1}
    assert ranks[8] == {"bm25": 2}


def test_rrf_handles_one_empty_arm():
    fused = reciprocal_rank_fusion({"dense": [], "bm25": [(3, 1.0), (4, 0.5)]})
    assert [p for p, _, _ in fused] == [3, 4]


def test_rrf_empty_input():
    assert reciprocal_rank_fusion({"dense": [], "bm25": []}) == []


def test_rrf_weights_shift_the_order():
    lists = {"dense": [(1, 0.9), (2, 0.8)], "bm25": [(2, 5.0), (1, 4.0)]}
    dense_heavy = reciprocal_rank_fusion(lists, weights={"dense": 3.0, "bm25": 1.0})
    bm25_heavy = reciprocal_rank_fusion(lists, weights={"dense": 1.0, "bm25": 3.0})
    assert dense_heavy[0][0] == 1
    assert bm25_heavy[0][0] == 2
