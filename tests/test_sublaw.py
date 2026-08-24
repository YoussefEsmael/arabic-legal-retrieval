"""Sub-law detection inside compilation documents.

``doc_00000`` bundles 18 separately-numbered statutes under one ``law_name``.
Without this, 14.1% of citations pointed at more than one different text,
because ``law_name + article_no`` is not a unique key in this corpus.
"""

from arabic_legal_rag.chunking.article import chunk_document_article
from arabic_legal_rag.chunking.segment import (
    find_article_candidates,
    find_sub_law_spans,
    sub_law_at,
    validate_article_sequence,
)
from arabic_legal_rag.config import ChunkConfig

#: Two statutes in one document, each numbering from 1 — the real pattern.
COMPILATION = (
    "قوانين الاحوال الشخصية "
    "القانون رقم 25 لسنة 1920 باحكام النفقة "
    "مادة 1 تجب النفقة للزوجة علي زوجها من تاريخ العقد الصحيح اذا سلمت نفسها اليه "
    "ولو حكما وتشمل النفقة الغذاء والكسوة والسكن ومصاريف العلاج وغير ذلك . "
    "مادة 2 المطلقة التي تستحق النفقة تعتبر نفقتها دينا من تاريخ الطلاق ولا يسقط "
    "الا بالاداء او الابراء وتكون دين ممتاز علي اموال الزوج المدين بها . "
    "مرسوم بقانون رقم 25 لسنة 1929 خاص ببعض احكام الاحوال الشخصية "
    "مادة 1 لا يقع طلاق السكران والمكره ولا يقع الطلاق المقترن بعدد لفظا او اشارة "
    "الا واحدة وذلك وفقا لما هو مقرر في احكام الشريعة الاسلامية الغراء . "
    "مادة 2 لا يقع الطلاق غير المنجز اذا قصد به الحمل علي فعل شيء او تركه فقط "
    "وذلك مراعاة للقواعد العامة المقررة في هذا الشان طبقا لاحكام القانون . "
)


def spans_for(text: str):
    articles = validate_article_sequence(find_article_candidates(text))
    return find_sub_law_spans(text, articles), articles


# --------------------------------------------------------------------------


def test_detects_two_statutes_in_one_document():
    spans, _ = spans_for(COMPILATION)
    assert len(spans) == 2


def test_each_statute_gets_a_distinct_label():
    spans, _ = spans_for(COMPILATION)
    labels = [s.label for s in spans]
    assert len(set(labels)) == len(labels)


def test_second_statute_named_from_its_enacting_formula():
    spans, _ = spans_for(COMPILATION)
    assert "1929" in spans[1].label


def test_the_two_article_ones_resolve_to_different_sub_laws():
    """The property that fixes the ambiguity."""
    spans, articles = spans_for(COMPILATION)
    first_articles = [a for a in articles if a.number == 1]
    assert len(first_articles) == 2
    resolved = {sub_law_at(spans, a.start) for a in first_articles}
    assert len(resolved) == 2, f"both article-1s collapsed to {resolved}"


def test_single_law_document_has_no_sub_laws():
    text = (
        "مادة 1 حكم اول طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
        "مادة 2 حكم ثان طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
        "مادة 3 حكم ثالث طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
    )
    spans, _ = spans_for(text)
    assert spans == []


def test_mukarrar_is_not_treated_as_a_restart():
    """'مادة 5 مكرر' after 'مادة 5' is an amendment, not a new statute."""
    text = (
        "مادة 4 حكم رابع طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص . "
        "مادة 5 حكم خامس طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص . "
        "مادة 5 مكرر حكم مضاف بتعديل لاحق علي هذا القانون وهو طويل بما يكفي . "
        "مادة 6 حكم سادس طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص . "
    )
    spans, _ = spans_for(text)
    assert spans == []


def test_unnamed_spans_still_get_unique_labels():
    """A restart with no enacting formula is still a distinct statute."""
    text = (
        "مادة 1 حكم اول طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
        "مادة 2 حكم ثان طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
        "مادة 1 حكم اخر تماما يبدأ ترقيما جديدا دون صيغة اصدار معلنة في النص . "
        "مادة 2 حكم ثان في القانون الجديد وهو طويل بما يكفي لهذا الفحص تماما . "
    )
    spans, _ = spans_for(text)
    assert len(spans) == 2
    assert spans[0].label != spans[1].label
    assert all(s.label for s in spans), "unnamed spans must still be identified"


def test_repeated_statute_label_is_disambiguated():
    """An enacting instrument plus its annexed law share a number — real case."""
    text = (
        "القانون رقم 77 لسنة 1943 بشان المواريث "
        "مادة 1 يعمل في المسائل المتعلقة بالمواريث بالاحكام المرافقة لهذا القانون . "
        "مادة 2 علي وزير العدل تنفيذ هذا القانون ويعمل به من تاريخ نشره بالجريدة . "
        "القانون رقم 77 لسنة 1943 الاحكام المرافقة "
        "مادة 1 يستحق الارث بموت المورث او باعتباره ميتا بحكم القاضي وفقا للشرع . "
        "مادة 2 يجب لاستحقاق الارث ان يكون الوارث حيا وقت موت المورث بحكم القانون . "
    )
    spans, _ = spans_for(text)
    assert len(spans) == 2
    assert spans[0].label != spans[1].label
    assert all("77" in s.label for s in spans)


# --------------------------------------------------------------------------
# Through the chunker
# --------------------------------------------------------------------------


def test_chunks_carry_sub_law_and_cite_uniquely():
    chunks = chunk_document_article(
        "doc_00001", "قوانين الاحوال الشخصية", ["احوال شخصية"],
        COMPILATION, ChunkConfig(strategy="article"),
    )
    tagged = [c for c in chunks if c.sub_law]
    assert tagged, "no chunk received a sub_law tag"
    for c in tagged:
        assert c.sub_law in c.citation()


def test_citation_distinguishes_the_two_article_ones():
    chunks = chunk_document_article(
        "doc_00001", "قوانين الاحوال الشخصية", ["احوال شخصية"],
        COMPILATION, ChunkConfig(strategy="article"),
    )
    firsts = [c for c in chunks if c.article_no and c.article_no.startswith("1")]
    citations = {c.citation() for c in firsts}
    assert len(citations) == len(firsts), f"citations collided: {citations}"


def test_single_law_chunks_have_no_sub_law():
    text = (
        "مادة 1 حكم اول طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
        "مادة 2 حكم ثان طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
        "مادة 3 حكم ثالث طويل بما يكفي لتجاوز الحد الادني المقرر في هذا الفحص تماما . "
    )
    chunks = chunk_document_article(
        "doc_1", "قانون تجريبي", [], text, ChunkConfig(strategy="article")
    )
    assert all(c.sub_law is None for c in chunks)


def test_sub_law_survives_json_roundtrip():
    import json

    from arabic_legal_rag.chunking.base import Chunk

    chunks = chunk_document_article(
        "doc_00001", "قوانين الاحوال الشخصية", [], COMPILATION,
        ChunkConfig(strategy="article"),
    )
    original = next(c for c in chunks if c.sub_law)
    restored = Chunk.from_dict(json.loads(original.to_json()))
    assert restored.sub_law == original.sub_law
    assert restored == original
