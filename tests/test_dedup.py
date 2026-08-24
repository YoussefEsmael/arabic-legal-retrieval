"""Retrieval-time deduplication.

The corpus ships 349 exactly-duplicated documents. Without this, a single query
can spend several of its k slots on the same text — observed live: identical
chunks at ranks 1 and 2 with identical reranker scores.
"""

from dataclasses import dataclass

from arabic_legal_rag.config import RetrievalConfig
from arabic_legal_rag.retrieval.retriever import Retriever

TEXT_A = "مادة 1 تجب النفقة للزوجة علي زوجها من تاريخ العقد الصحيح اذا سلمت نفسها اليه ."
TEXT_B = "مادة 3 يعاقب بالحبس كل من ارتكب جريمة السرقة المنصوص عليها في هذا القانون ."


@dataclass
class FakeChunk:
    text: str
    chunk_id: str
    doc_id: str = "d"
    n_tokens: int = 50

    def citation(self):
        return self.chunk_id

    def embed_text(self):
        return self.text


class FakeStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.dense = None
        self.bm25 = None

    def get(self, pos):
        return self.chunks[pos]


def make_retriever(chunks, **cfg_kw):
    cfg = RetrievalConfig(mode="dense", use_reranker=False, top_k=5, **cfg_kw)
    return Retriever(FakeStore(chunks), cfg)


def test_exact_duplicates_collapse_to_one():
    chunks = [
        FakeChunk(TEXT_A, "c0"),
        FakeChunk(TEXT_A, "c1"),  # duplicate document in the corpus
        FakeChunk(TEXT_B, "c2"),
    ]
    r = make_retriever(chunks)
    ordered = [(0, 0.9, {}), (1, 0.8, {}), (2, 0.7, {})]
    kept = r._deduplicate(ordered)
    assert [p for p, _, _ in kept] == [0, 2]


def test_highest_ranked_duplicate_is_the_one_kept():
    chunks = [FakeChunk(TEXT_A, "c0"), FakeChunk(TEXT_A, "c1")]
    r = make_retriever(chunks)
    kept = r._deduplicate([(1, 0.95, {}), (0, 0.5, {})])
    assert [p for p, _, _ in kept] == [1]


def test_whitespace_and_orthographic_variants_are_near_duplicates():
    """An exact-hash pass at index time would miss these; normalisation catches them."""
    variant = TEXT_A.replace("علي", "على").replace("  ", " ") + "   "
    chunks = [FakeChunk(TEXT_A, "c0"), FakeChunk(variant, "c1")]
    r = make_retriever(chunks)
    assert len(r._deduplicate([(0, 0.9, {}), (1, 0.8, {})])) == 1


def test_distinct_texts_are_preserved():
    chunks = [FakeChunk(TEXT_A, "c0"), FakeChunk(TEXT_B, "c1")]
    r = make_retriever(chunks)
    assert len(r._deduplicate([(0, 0.9, {}), (1, 0.8, {})])) == 2


def test_amended_edition_is_not_suppressed_as_a_duplicate():
    """Regression: a 300-char prefix key silently dropped amended articles.

    Egyptian statutes recur as amended editions — same article, same opening,
    extra provisions appended. Measured on the article index, 606 chunks across
    166 groups shared a 300-character opening while differing in full text, so
    the prefix key was suppressing live provisions in favour of the superseded
    edition that happened to rank higher.
    """
    shared_opening = (
        "مادة 24 يجب علي مامور الضبط القضايي ان يبلغ النيابة العامة بجميع "
        "الجرايم التي تقع في دايرة اختصاصه فور علمه بها وعليه ان ينتقل "
        "الي محل الواقعة لاجراء المعاينة اللازمة وان يتخذ من الاجراءات "
        "التحفظية ما يلزم للمحافظة علي ادلة الجريمة وان يثبت ذلك كله في "
        "محضر يوقعه ويرسله الي النيابة العامة مع الاوراق المتعلقة به "
    ) * 2  # comfortably past any prefix window
    amended = shared_opening + "ويعاقب المخالف بالحبس مدة لا تجاوز سنة ."

    chunks = [FakeChunk(shared_opening, "old"), FakeChunk(amended, "amended")]
    r = make_retriever(chunks)
    kept = r._deduplicate([(0, 0.9, {}), (1, 0.8, {})])
    assert len(kept) == 2, "amended edition was suppressed as a duplicate"


def test_dedup_can_be_disabled_for_ablation():
    chunks = [FakeChunk(TEXT_A, "c0"), FakeChunk(TEXT_A, "c1")]
    r = make_retriever(chunks, deduplicate=False)
    assert r.cfg.deduplicate is False
    # _deduplicate itself always dedupes; the flag gates whether retrieve() calls it.
    assert len(r._deduplicate([(0, 0.9, {}), (1, 0.8, {})])) == 1


def test_dedup_frees_slots_for_new_content():
    """The point of the fix: k slots hold k *distinct* provisions."""
    chunks = [FakeChunk(TEXT_A, f"c{i}") for i in range(4)] + [FakeChunk(TEXT_B, "c4")]
    r = make_retriever(chunks)
    ordered = [(i, 1.0 - i * 0.1, {}) for i in range(5)]
    kept = r._deduplicate(ordered)
    texts = {r.store.get(p).text for p, _, _ in kept}
    assert texts == {TEXT_A, TEXT_B}
