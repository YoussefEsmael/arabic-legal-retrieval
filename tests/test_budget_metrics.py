"""Budget-matched recall — the control for the chunk-size confound."""

from dataclasses import dataclass

from arabic_legal_rag.evaluation.dataset import EvalQuestion, GoldRef, make_probes
from arabic_legal_rag.evaluation.metrics import aggregate, score_question

ARTICLE = (
    "تجب النفقة للزوجة علي زوجها من تاريخ العقد الصحيح اذا سلمت نفسها اليه ولو حكما "
    "حتي لو كانت موسرة او مختلفة معه في الدين ولا يمنع مرض الزوجة من استحقاقها للنفقة ."
)
FILLER = "نص قانوني لا صلة له بالسؤال المطروح في هذه الحالة على الاطلاق ."


@dataclass
class FakeChunk:
    text: str
    n_tokens: int
    doc_id: str = "doc_other"
    chunk_id: str = "c"

    def citation(self):
        return "x"


@dataclass
class FakeHit:
    chunk: FakeChunk
    score: float = 1.0

    def to_dict(self):
        return {"chunk_id": self.chunk.chunk_id, "citation": "x", "score": self.score}


def question():
    return EvalQuestion(
        qid="q1", question="متى تجب النفقة؟", question_type="retrievable",
        gold=[GoldRef(doc_id="doc_1", law_title="ق", article_no="1",
                      probes=make_probes(ARTICLE))],
    )


def test_tokens_to_hit_counts_everything_up_to_and_including_the_hit():
    hits = [
        FakeHit(FakeChunk(FILLER, n_tokens=500)),
        FakeHit(FakeChunk(ARTICLE, n_tokens=200, doc_id="doc_1")),
    ]
    r = score_question(question(), hits)
    assert r.first_hit_rank == 2
    assert r.tokens_to_first_hit == 700


def test_miss_has_no_token_cost():
    r = score_question(question(), [FakeHit(FakeChunk(FILLER, n_tokens=500))])
    assert r.tokens_to_first_hit is None
    assert r.recall_at_budget(10_000) == 0.0


def test_recall_at_budget_respects_the_budget():
    hits = [
        FakeHit(FakeChunk(FILLER, n_tokens=512)),
        FakeHit(FakeChunk(FILLER, n_tokens=512)),
        FakeHit(FakeChunk(ARTICLE, n_tokens=200, doc_id="doc_1")),
    ]
    r = score_question(question(), hits)
    assert r.tokens_to_first_hit == 1224
    assert r.recall_at_budget(1024) == 0.0
    assert r.recall_at_budget(2560) == 1.0


def test_small_chunks_reach_the_answer_within_a_tighter_budget():
    """The confound this metric exists to control.

    Both configurations find the gold article at rank 2. The one with smaller
    chunks gets there inside a 1,024-token budget; the one with 512-token
    windows does not — despite identical recall@k.
    """
    big = [
        FakeHit(FakeChunk(FILLER, n_tokens=640)),
        FakeHit(FakeChunk(ARTICLE, n_tokens=640, doc_id="doc_1")),
    ]
    small = [
        FakeHit(FakeChunk(FILLER, n_tokens=200)),
        FakeHit(FakeChunk(ARTICLE, n_tokens=200, doc_id="doc_1")),
    ]
    r_big = score_question(question(), big)
    r_small = score_question(question(), small)

    assert r_big.recall_at(5) == r_small.recall_at(5) == 1.0  # identical recall@k
    assert r_big.tokens_to_first_hit == 1280  # over a 1,024-token budget
    assert r_small.tokens_to_first_hit == 400  # comfortably inside it
    assert r_big.recall_at_budget(1024) == 0.0
    assert r_small.recall_at_budget(1024) == 1.0
    # Given enough budget the difference disappears — the metric measures
    # efficiency of context use, not a permanent advantage.
    assert r_big.recall_at_budget(2560) == r_small.recall_at_budget(2560) == 1.0


def test_aggregate_reports_budget_recall_and_mean_cost():
    hits = [FakeHit(FakeChunk(ARTICLE, n_tokens=200, doc_id="doc_1"))]
    m = aggregate([score_question(question(), hits)])
    assert m.recall_at_budget[1024] == 1.0
    assert m.mean_tokens_to_hit == 200


def test_aggregate_handles_all_misses():
    m = aggregate([score_question(question(), [FakeHit(FakeChunk(FILLER, n_tokens=50))])])
    assert m.mean_tokens_to_hit is None
    assert m.recall_at_budget[5120] == 0.0
