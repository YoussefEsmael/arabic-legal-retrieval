"""Structural segmentation — heading vs cross-reference.

These tests encode the corpus finding that the whole chunking strategy rests
on: `مادة 5` starting a provision is a boundary, `المادة 549 من القانون المدني`
inside a sentence is a citation and must not be one.
"""

import pytest

from arabic_legal_rag.chunking.segment import (
    find_article_candidates,
    find_hierarchy_markers,
    segment_document,
    validate_article_sequence,
)

STATUTE = (
    "قانون تجريبي الباب الاول في النفقة "
    "مادة 1 تجب النفقة للزوجة علي زوجها من تاريخ العقد الصحيح اذا سلمت نفسها اليه . "
    "مادة 2 المطلقة التي تستحق النفقة تعتبر نفقتها دينا من تاريخ الطلاق . "
    "الباب الثاني في الطلاق "
    "مادة 3 يقع الطلاق بلفظ صريح او كناية مع النية علي ما هو مقرر شرعا . "
)

RULING = (
    "الصلح من اللازم لاعتبار العقد صلحا فى معنى المادة 549 من القانون المدنى وجوب "
    "ان يتنازل كل من الطرفين عن جزء من ادعائه فى سبيل الحصول على الجزء الباقى ، "
    "و لا وجه للقول ببطلان الاقرار على سند من المادة 551 من القانون المدنى . "
)


def test_finds_article_headings_in_statute():
    labels = [m.label for m in validate_article_sequence(find_article_candidates(STATUTE))]
    assert labels == ["مادة 1", "مادة 2", "مادة 3"]


def test_cross_references_are_not_headings():
    """The core discriminator: 'المادة 549 من القانون المدني' is a citation."""
    accepted = validate_article_sequence(find_article_candidates(RULING))
    assert accepted == [], f"citations wrongly treated as headings: {accepted}"


def test_ruling_document_is_not_split_at_citations():
    segments = segment_document(RULING)
    assert len(segments) == 1
    assert segments[0].kind == "preamble"


def test_definite_form_lowers_the_prior():
    bare = find_article_candidates("نص القانون . مادة 7 يعاقب كل من خالف ذلك .")
    definite = find_article_candidates("وذلك طبقا لنص المادة 7 من القانون المدنى .")
    assert bare[0].prior > definite[0].prior


def test_followed_by_min_marks_a_reference():
    cands = find_article_candidates("عملا بأحكام المادة 12 من قانون العقوبات .")
    assert cands[0].prior < 0.45


def test_hierarchy_headers_detected():
    labels = [m.label for m in find_hierarchy_markers(STATUTE)]
    assert "الباب الاول" in labels
    assert "الباب الثاني" in labels


def test_section_path_tracks_hierarchy():
    segments = segment_document(STATUTE)
    by_label = {s.label: s for s in segments if s.label}
    assert by_label["مادة 1"].section_path == ["الباب الاول"]
    assert by_label["مادة 3"].section_path == ["الباب الثاني"]


def test_prose_use_of_bab_is_not_a_header():
    # "الباب المفتوح" is a noun phrase, not a section heading.
    assert find_hierarchy_markers("دخل من الباب المفتوح ثم خرج") == []


def test_segments_cover_the_document_without_gaps():
    """No text may be silently dropped between segments."""
    segments = segment_document(STATUTE)
    assert segments[0].start == 0
    assert segments[-1].end == len(STATUTE)
    for a, b in zip(segments, segments[1:]):
        assert a.end == b.start


def test_numbering_reset_accepted_when_it_continues():
    """A document concatenating two laws restarts at 1; that is a real heading."""
    text = (
        "مادة 1 حكم اول . مادة 2 حكم ثان . قانون اخر "
        "مادة 1 حكم اول من القانون الثاني . مادة 2 حكم ثان منه . "
    )
    labels = [m.label for m in validate_article_sequence(find_article_candidates(text))]
    assert labels.count("مادة 1") == 2, labels


def test_isolated_backward_number_rejected():
    """A lone backward jump that nothing continues from is a citation."""
    text = (
        "مادة 10 حكم . مادة 11 حكم اخر . مادة 12 حكم ثالث . "
        "وهو ما يخالف مادة 3 السابق ذكرها . مادة 13 حكم رابع . "
    )
    labels = [m.label for m in validate_article_sequence(find_article_candidates(text))]
    assert "مادة 3" not in labels, labels


def test_mukarrar_articles_kept():
    text = "مادة 5 حكم اصلي . مادة 5 مكرر حكم مضاف بتعديل لاحق علي القانون . "
    labels = [m.label for m in validate_article_sequence(find_article_candidates(text))]
    assert any("مكرر" in lb for lb in labels)


def test_empty_document():
    assert segment_document("") == []
    assert segment_document("   ") == []


@pytest.mark.parametrize("text", ["مادة", "المادة من", "الطعن رقم"])
def test_malformed_markers_do_not_crash(text):
    segment_document(text)
