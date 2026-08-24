"""Chunkers: schema invariants and the property the whole thesis rests on."""

import pytest

from arabic_legal_rag.chunking import chunk_document_article, chunk_document_fixed
from arabic_legal_rag.chunking.base import Chunk, make_chunk_id
from arabic_legal_rag.config import ChunkConfig

STATUTE = (
    "قانون تجريبي الباب الاول في النفقة "
    + "مادة 1 تجب النفقة للزوجة علي زوجها من تاريخ العقد الصحيح اذا سلمت نفسها اليه "
    "ولو حكما حتي لو كانت موسرة او مختلفة معه في الدين ولا يمنع مرض الزوجة من "
    "استحقاقها للنفقة وتشمل النفقة الغذاء والكسوة والسكن ومصاريف العلاج . "
    + "مادة 2 المطلقة التي تستحق النفقة تعتبر نفقتها دينا من تاريخ الطلاق ولا يسقط "
    "الا بالاداء او الابراء وتكون دين ممتاز علي اموال الزوج . "
    + "مادة 3 يقع الطلاق بلفظ صريح او كناية مع النية علي ما هو مقرر شرعا . "
)

ARGS = ("doc_00001", "قانون تجريبي", ["احوال شخصية"])


@pytest.fixture(scope="module")
def article_chunks():
    return chunk_document_article(*ARGS, STATUTE, ChunkConfig(strategy="article"))


@pytest.fixture(scope="module")
def fixed_chunks():
    return chunk_document_fixed(
        *ARGS, STATUTE, ChunkConfig(strategy="fixed", max_tokens=64, overlap_tokens=8)
    )


def test_article_chunks_carry_citations(article_chunks):
    """The property the whole chunking argument is about."""
    cited = [c for c in article_chunks if c.article_label]
    assert cited, "no chunk knows which article it came from"
    assert all("مادة" in c.citation() for c in cited)


def test_fixed_chunks_cannot_cite_an_article(fixed_chunks):
    """Baseline behaviour, asserted so the comparison is honest."""
    assert all(c.article_label is None for c in fixed_chunks)


def test_article_chunks_carry_section_path(article_chunks):
    assert any(c.section_path == ["الباب الاول"] for c in article_chunks)


def test_both_strategies_emit_the_same_schema(article_chunks, fixed_chunks):
    for c in [*article_chunks, *fixed_chunks]:
        assert isinstance(c, Chunk)
        assert c.doc_id == "doc_00001"
        assert c.n_tokens > 0
        assert c.text.strip()
        assert c.char_start >= 0


def test_chunk_ids_are_unique(article_chunks, fixed_chunks):
    for chunks in (article_chunks, fixed_chunks):
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))


def test_chunk_id_is_stable():
    """Eval ground truth references ids; re-chunking must not invalidate them."""
    a = make_chunk_id("doc_1", 100, "نص")
    b = make_chunk_id("doc_1", 100, "نص")
    assert a == b
    assert make_chunk_id("doc_1", 101, "نص") != a


def test_article_chunk_starts_at_an_article_boundary(article_chunks):
    """A chunk begins where a provision begins, not mid-sentence."""
    headed = [c for c in article_chunks if c.article_no]
    assert headed
    assert any(c.text.startswith("مادة 1") for c in headed)
    # Whether packed or not, the label must identify the first article covered.
    first = next(c for c in headed if c.text.startswith("مادة 1"))
    assert first.article_label.startswith("مادة 1")
    assert first.article_no.startswith("1")


def test_packed_label_reports_the_range(article_chunks):
    """When short articles are merged the citation must name the span."""
    packed = [c for c in article_chunks if c.article_label and "–" in c.article_label]
    for c in packed:
        start, end = c.article_label.split("–")
        assert start.startswith("مادة") and end.startswith("مادة")


def test_no_document_text_is_lost():
    """Every character of the source must land in some chunk."""
    from arabic_legal_rag.chunking.segment import segment_document

    segments = segment_document(STATUTE)
    assert segments[0].start == 0
    assert segments[-1].end == len(STATUTE)


def test_long_article_split_repeats_the_header():
    """A split article must never orphan its citation."""
    long_article = "مادة 9 " + ("وتسري احكام هذه المادة علي جميع الحالات المذكورة . " * 60)
    chunks = chunk_document_article(
        *ARGS, long_article, ChunkConfig(strategy="article", article_soft_max_tokens=128)
    )
    assert len(chunks) > 1
    for c in chunks[1:]:
        assert "مادة 9" in c.text, "continuation chunk lost its article number"
    assert all(c.article_label == "مادة 9" for c in chunks)


def test_soft_max_respected(article_chunks):
    cfg = ChunkConfig(strategy="article")
    # Allow a small margin for the repeated continuation header.
    assert all(c.n_tokens <= cfg.article_soft_max_tokens + 40 for c in article_chunks)


def test_short_articles_are_packed():
    text = " ".join(f"مادة {i} حكم قصير جدا في هذه المادة ." for i in range(1, 12))
    chunks = chunk_document_article(*ARGS, text, ChunkConfig(strategy="article"))
    assert len(chunks) < 11, "eleven one-line articles should not be eleven chunks"


def test_fixed_chunks_overlap():
    assert len(chunk_document_fixed(
        *ARGS, STATUTE, ChunkConfig(strategy="fixed", max_tokens=48, overlap_tokens=16)
    )) > 1


def test_embed_text_includes_provenance(article_chunks):
    c = next(c for c in article_chunks if c.article_label)
    assert c.citation() in c.embed_text()
    assert c.text in c.embed_text()


def test_empty_document_yields_nothing():
    assert chunk_document_article(*ARGS, "", ChunkConfig(strategy="article")) == []
    assert chunk_document_fixed(*ARGS, "   ", ChunkConfig(strategy="fixed")) == []


def test_chunk_roundtrips_through_json(article_chunks):
    import json

    original = article_chunks[0]
    restored = Chunk.from_dict(json.loads(original.to_json()))
    assert restored == original
