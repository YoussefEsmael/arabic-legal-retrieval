"""Edition-aware retrieval metrics: rule recall vs edition currency."""

from __future__ import annotations

from dataclasses import dataclass

from arabic_legal_rag.arabic import normalize_aggressive
from arabic_legal_rag.editions import EditionInfo, EditionRegistry, rank_family
from arabic_legal_rag.evaluation.dataset import EvalQuestion, GoldRef
from arabic_legal_rag.evaluation.metrics import score_question


@dataclass
class FakeChunk:
    text: str
    doc_id: str
    article_label: str | None = None
    n_tokens: int = 40


@dataclass
class FakeHit:
    chunk: FakeChunk
    score: float = 1.0

    def to_dict(self):
        return {"doc_id": self.chunk.doc_id, "score": self.score}


def registry():
    return EditionRegistry([
        rank_family("fam_006", "المرافعات", [
            EditionInfo("doc_00177", "L", claims_latest=True,
                        amendments=((76, 2007),), variant=1),
            EditionInfo("doc_02371", "L", claims_latest=True,
                        amendments=((76, 2007),), variant=1),
            EditionInfo("doc_00001", "L", variant=0),
        ]),
        rank_family("fam_008", "المدني", [
            EditionInfo("doc_00007", "L", variant=0),
            EditionInfo("doc_00239", "L", variant=1),
        ]),
    ])


GOLD_TEXT = "لمؤجر العقار ان يوقع في مواجهة المستاجر الحجز التحفظي على المنقولات"
#: Probes are stored normalised (see ``dataset.make_probes``), so a test that
#: passes raw text would never match and would prove nothing.
GOLD_PROBE = normalize_aggressive(GOLD_TEXT)


def question(doc_id="doc_00177", article_no="317"):
    return EvalQuestion(
        qid="q1", question="س", question_type="retrievable",
        gold=[GoldRef(doc_id=doc_id, law_title="المرافعات",
                      article_no=article_no, probes=[GOLD_PROBE])],
    )


def test_exact_probe_hit_sets_both_ranks():
    hits = [FakeHit(FakeChunk(GOLD_TEXT, "doc_00177", "مادة 317"))]
    r = score_question(question(), hits, registry=registry())
    assert r.first_hit_rank == 1
    assert r.first_rule_hit_rank == 1
    assert r.cited_current_edition is True


def test_other_edition_misses_probe_but_counts_as_the_rule():
    """Same article of the same statute, but the probe cannot match it.

    Note what does *not* break a probe: ``normalize_aggressive`` already folds
    `فى`/`في` and `علي`/`على`, so pure orthographic variation is bridged. What
    defeats a contiguous substring is a real textual difference — an inserted
    clause, a transcription typo, or a different packing of articles into one
    chunk. Article 317 is exactly that case, the editions differing by an
    inserted "او المستاجر من الباطن".
    """
    other = ("لمؤجر العقار ان يوقع فى مواجهة المستاجر او المستاجر من الباطن "
             "الحجز التحفظى علي المنقولات")
    hits = [FakeHit(FakeChunk(other, "doc_00001", "مادة 316 – مادة 317"))]
    r = score_question(question(), hits, registry=registry())
    assert r.first_hit_rank is None, "strict recall must stay strict"
    assert r.first_rule_hit_rank == 1
    assert r.cited_current_edition is False, "doc_00001 is superseded"


def test_rule_recall_never_beats_strict_recall_in_rank():
    hits = [
        FakeHit(FakeChunk("لا شيء", "doc_00001", "مادة 317")),
        FakeHit(FakeChunk(GOLD_TEXT, "doc_00177", "مادة 317")),
    ]
    r = score_question(question(), hits, registry=registry())
    assert r.first_rule_hit_rank == 1
    assert r.first_hit_rank == 2
    assert r.rule_recall_at(1) == 1.0 and r.recall_at(1) == 0.0


def test_unrelated_law_sharing_an_article_number_is_not_a_rule_hit():
    """Civil Code and Procedure share 342 article numbers by coincidence."""
    hits = [FakeHit(FakeChunk("نص آخر", "doc_00239", "مادة 317"))]
    r = score_question(question(), hits, registry=registry())
    assert r.first_rule_hit_rank is None


def test_wrong_article_same_family_is_not_a_rule_hit():
    hits = [FakeHit(FakeChunk("نص آخر", "doc_00001", "مادة 500"))]
    r = score_question(question(), hits, registry=registry())
    assert r.first_rule_hit_rank is None


def test_co_equal_family_reports_no_currency_verdict():
    """No version evidence means no member can be called superseded."""
    q = EvalQuestion(
        qid="q2", question="س", question_type="retrievable",
        gold=[GoldRef(doc_id="doc_00239", law_title="المدني",
                      article_no="1", probes=[normalize_aggressive("نص لا يطابق")])],
    )
    hits = [FakeHit(FakeChunk("صيغة أخرى", "doc_00007", "مادة 1"))]
    r = score_question(q, hits, registry=registry())
    assert r.first_rule_hit_rank == 1
    assert r.cited_current_edition is None


def test_without_registry_existing_metrics_are_unchanged():
    """Results predating edition support must stay comparable."""
    hits = [FakeHit(FakeChunk(GOLD_TEXT, "doc_00177", "مادة 317"))]
    r = score_question(question(), hits, registry=None)
    assert r.first_hit_rank == 1
    assert r.first_rule_hit_rank == 1  # textual hit still counts
    assert r.cited_current_edition is None

    other = FakeHit(FakeChunk("صيغة مختلفة", "doc_00001", "مادة 317"))
    r2 = score_question(question(), [other], registry=None)
    assert r2.first_rule_hit_rank is None, "no registry -> no cross-edition credit"
