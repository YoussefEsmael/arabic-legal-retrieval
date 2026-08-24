"""Retrieval metrics and the probe-based gold matching."""

from dataclasses import dataclass, field

import pytest

from arabic_legal_rag.evaluation.dataset import EvalQuestion, GoldRef, make_probes
from arabic_legal_rag.evaluation.metrics import (
    aggregate,
    chunk_hits_gold,
    guardrail_metrics,
    score_question,
)

ARTICLE = (
    "تجب النفقة للزوجة علي زوجها من تاريخ العقد الصحيح اذا سلمت نفسها اليه ولو حكما "
    "حتي لو كانت موسرة او مختلفة معه في الدين ولا يمنع مرض الزوجة من استحقاقها للنفقة "
    "وتشمل النفقة الغذاء والكسوة والسكن ومصاريف العلاج وغير ذلك بما يقتضي به الشرع ."
)


@dataclass
class FakeChunk:
    text: str
    doc_id: str = "doc_1"
    chunk_id: str = "c1"

    def citation(self):
        return "قانون تجريبي"


@dataclass
class FakeHit:
    chunk: FakeChunk
    score: float = 1.0

    def to_dict(self):
        return {"chunk_id": self.chunk.chunk_id, "citation": "x", "score": self.score}


def gold(probes=None):
    return GoldRef(
        doc_id="doc_1",
        law_title="قانون تجريبي",
        article_no="1",
        probes=probes if probes is not None else make_probes(ARTICLE),
    )


def question(qtype="retrievable", g=None):
    return EvalQuestion(
        qid="q1", question="متى تجب النفقة؟", question_type=qtype,
        gold=[g if g is not None else gold()],
    )


# --------------------------------------------------------------------------


def test_probes_are_spread_through_the_article():
    probes = make_probes(ARTICLE, n=4)
    assert len(probes) == 4
    # A mid-article probe must not be the opening text.
    assert probes[0] != probes[-1]


def test_probes_handle_short_text():
    assert len(make_probes("نص قصير")) == 1


def test_chunk_containing_article_start_hits():
    assert chunk_hits_gold(ARTICLE[:120], gold())


def test_chunk_containing_only_article_middle_still_hits():
    """The fairness property: a chunk covering the middle must count."""
    middle = ARTICLE[len(ARTICLE) // 2 :]
    assert chunk_hits_gold(middle, gold())


def test_unrelated_chunk_does_not_hit():
    assert not chunk_hits_gold("يعاقب بالحبس كل من ارتكب جريمة السرقة .", gold())


def test_matching_is_normalisation_insensitive():
    """Gold probes are normalised; a differently-spelled chunk must still match."""
    variant = ARTICLE.replace("علي", "على").replace("اذا", "إذا")
    assert chunk_hits_gold(variant, gold())


# --------------------------------------------------------------------------


def test_first_hit_rank_and_recall():
    hits = [
        FakeHit(FakeChunk("نص غير ذي صلة عن السرقة", doc_id="doc_9")),
        FakeHit(FakeChunk(ARTICLE)),
    ]
    r = score_question(question(), hits)
    assert r.first_hit_rank == 2
    assert r.recall_at(1) == 0.0
    assert r.recall_at(3) == 1.0
    assert r.rr_at(5) == pytest.approx(0.5)


def test_miss_scores_zero():
    hits = [FakeHit(FakeChunk("لا صلة", doc_id="doc_9"))]
    r = score_question(question(), hits)
    assert r.first_hit_rank is None
    assert r.recall_at(10) == 0.0
    assert r.ndcg_at(10) == 0.0


def test_doc_recall_separate_from_chunk_recall():
    """Right law, wrong article — doc recall should catch it, chunk recall should not."""
    hits = [FakeHit(FakeChunk("مادة اخري من نفس القانون", doc_id="doc_1"))]
    r = score_question(question(), hits)
    assert r.first_hit_rank is None
    assert r.first_doc_hit_rank == 1


def test_coverage_rewards_retrieving_the_whole_article():
    whole = score_question(question(), [FakeHit(FakeChunk(ARTICLE))])
    fragment = score_question(question(), [FakeHit(FakeChunk(ARTICLE[:100]))])
    assert whole.coverage == 1.0
    assert fragment.coverage < 1.0


def test_coverage_accumulates_across_chunks():
    """Two fragments together should cover more than either alone."""
    half = len(ARTICLE) // 2
    both = score_question(
        question(),
        [FakeHit(FakeChunk(ARTICLE[:half + 40])), FakeHit(FakeChunk(ARTICLE[half - 40:]))],
    )
    assert both.coverage > score_question(
        question(), [FakeHit(FakeChunk(ARTICLE[:half + 40]))]
    ).coverage


def test_ndcg_decays_with_rank():
    early = score_question(question(), [FakeHit(FakeChunk(ARTICLE))])
    late = score_question(
        question(),
        [FakeHit(FakeChunk("لا صلة", doc_id="d9"))] * 4 + [FakeHit(FakeChunk(ARTICLE))],
    )
    assert early.ndcg_at(10) > late.ndcg_at(10)


# --------------------------------------------------------------------------


def test_aggregate_excludes_non_retrievable_questions():
    """Out-of-scope questions have no gold; averaging them in would be wrong."""
    hits = [FakeHit(FakeChunk(ARTICLE))]
    results = [
        score_question(question(), hits),
        score_question(question("out_of_scope"), []),
        score_question(question("no_retrieval"), []),
    ]
    m = aggregate(results)
    assert m.n_questions == 1
    assert m.recall_at_k[1] == 1.0


def test_aggregate_on_empty_input():
    assert aggregate([]).n_questions == 0


def test_guardrail_metrics_report_both_directions():
    answerable = score_question(question(), [FakeHit(FakeChunk(ARTICLE), score=5.0)])
    unanswerable = score_question(
        question("out_of_scope"), [FakeHit(FakeChunk("لا صلة", doc_id="d9"), score=-2.0)]
    )
    m = guardrail_metrics([answerable, unanswerable], threshold=1.0)
    assert m.abstain_recall == 1.0
    assert m.false_abstain_rate == 0.0


def test_guardrail_threshold_too_high_causes_false_abstains():
    answerable = score_question(question(), [FakeHit(FakeChunk(ARTICLE), score=5.0)])
    m = guardrail_metrics([answerable], threshold=99.0)
    assert m.false_abstain_rate == 1.0
