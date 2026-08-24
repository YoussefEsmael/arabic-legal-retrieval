"""Deterministic contextual enrichment of embedded text."""

from __future__ import annotations

from arabic_legal_rag import config as C
from arabic_legal_rag.chunking.base import Chunk
from arabic_legal_rag.chunking.context import (
    GENRE_RULING,
    GENRE_STATUTE,
    context_prefix,
    genre_label,
    subject_labels,
)


def make_chunk(**kw) -> Chunk:
    base = dict(
        chunk_id="d:0:x", doc_id="d", law_name="قانون العمل",
        categories=["العمل"], text="نص المادة", n_tokens=3,
        strategy="article", segment_kind="article",
        article_no="5", article_label="مادة 5",
    )
    base.update(kw)
    return Chunk(**base)


def test_genre_from_segment_kind():
    assert genre_label("ruling") == GENRE_RULING
    for kind in ("article", "preamble", "window"):
        assert genre_label(kind) == GENRE_STATUTE


def test_collection_categories_are_dropped():
    """The scrape-source names carry no subject information."""
    assert subject_labels(["النقض و المحكمة الادارية", "إيجار"]) == ["إيجار"]
    assert subject_labels(["القوانين والتشريعات"]) == []


def test_volume_suffix_collapses_onto_collection_name():
    """"نقض مدني جزء اول" must hit the same stoplist entry as "نقض مدني"."""
    assert subject_labels(["نقض مدني جزء اول", "نقض جنائي الجزء الاول"]) == []


def test_category_implied_by_law_name_is_dropped():
    assert subject_labels(["الدستور"], law_name="الدستور") == []
    assert subject_labels(["إيجار"], law_name="الدستور") == ["إيجار"]


def test_law_name_underscores_do_not_defeat_the_match():
    """Corpus law names use underscores: "قوانين_الأحوال_الشخصية"."""
    assert subject_labels(["الاحوال الشخصية"],
                          law_name="قوانين_الأحوال_الشخصية") == []


def test_subjects_are_capped_and_deduplicated():
    got = subject_labels(["إيجار", "إثبات", "دعوى"], limit=2)
    assert got == ["إيجار", "إثبات"]
    assert subject_labels(["إيجار", "ايجار"]) == ["إيجار"]


def test_prefix_contains_citation_genre_and_subject():
    c = make_chunk()
    prefix = context_prefix(c.citation(), c.segment_kind, c.categories, c.law_name)
    assert c.citation() in prefix
    assert GENRE_STATUTE in prefix
    assert "العمل" not in prefix.replace(c.citation(), "")  # implied by law name


def test_embed_text_is_unchanged_when_flag_is_off():
    """Existing indexes must stay byte-identical, or their vectors are invalid."""
    c = make_chunk()
    assert c.embed_text() == f"[{c.citation()}]\n{c.text}"
    assert c.embed_text(contextual=False) == c.embed_text()


def test_embed_text_adds_genre_and_keeps_body():
    c = make_chunk(categories=["إيجار"])
    enriched = c.embed_text(contextual=True)
    assert c.citation() in enriched
    assert GENRE_STATUTE in enriched
    assert "إيجار" in enriched
    assert enriched.endswith(c.text)


def test_ruling_and_statute_get_different_prefixes():
    """The 19% of misses where a ruling outranked a statute need this split."""
    art = make_chunk(segment_kind="article").embed_text(contextual=True)
    rul = make_chunk(segment_kind="ruling", article_label=None,
                     ruling_ref="الطعن رقم 1 لسنة 2").embed_text(contextual=True)
    assert GENRE_STATUTE in art and GENRE_RULING not in art
    assert GENRE_RULING in rul and GENRE_STATUTE not in rul


def test_contextual_variant_gets_its_own_index_dir():
    """Otherwise it would silently overwrite the shipped index."""
    assert C.IMPROVED_CONTEXTUAL.index_dir != C.IMPROVED.index_dir
    assert C.IMPROVED_CONTEXTUAL.index_dir.name.endswith("_ctx")


def test_contextual_variant_reuses_the_same_chunk_file():
    """Enrichment changes embedded text only — re-chunking would be waste."""
    assert C.IMPROVED_CONTEXTUAL.chunks_path == C.IMPROVED.chunks_path
