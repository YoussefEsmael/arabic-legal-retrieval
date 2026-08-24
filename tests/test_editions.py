"""Edition families: same statute, different amendment states."""

from __future__ import annotations

from arabic_legal_rag.editions import (
    EditionInfo,
    EditionRegistry,
    parse_edition,
    rank_family,
)

AMENDED = (
    "قانون المرافعات المدنية والتجارية طبقا للاحدث التعديلات قانون رقم 13 "
    "لسنة 1986 باصدار قانون المرافعات والمعدل بالقانون رقم 76 لسنة 2007"
)
PLAIN = "مادة 1 تسرى قوانين المرافعات على ما لم يكن فصل فيه من الدعاوى"


def test_markers_survive_aggressive_normalisation():
    """Regression: patterns spelt `لسنة` matched nothing once ة folded to ه."""
    info = parse_edition("d1", "قانون المرافعات", AMENDED)
    assert info.claims_latest is True
    assert (76, 2007) in info.amendments
    assert info.issued is not None
    assert info.has_evidence is True


def test_document_without_markers_has_no_evidence():
    info = parse_edition("d2", "قانون المرافعات", PLAIN)
    assert info.claims_latest is False
    assert info.amendments == ()
    assert info.has_evidence is False


def test_recency_ignores_enacting_year():
    """Regression: a compilation naming a different statute's later enacting
    year was ranked above a valid co-equal edition."""
    a = EditionInfo("a", "L", claims_latest=True, issued=(52, 1975))
    b = EditionInfo("b", "L", claims_latest=True, issued=(49, 1977))
    assert a.recency_key == b.recency_key


def test_amendment_year_outranks_no_evidence():
    old = EditionInfo("old", "L")
    new = EditionInfo("new", "L", claims_latest=True, amendments=((76, 2007),))
    assert new.recency_key > old.recency_key


def test_ranking_is_over_variants_not_documents():
    """The current edition published twice is not a tie.

    doc_00177 and doc_02371 hold identical text; treating them as competing
    documents left the Code of Procedure family unrankable.
    """
    fam = rank_family("fam", "المرافعات", [
        EditionInfo("doc_00177", "L", claims_latest=True,
                    amendments=((76, 2007),), variant=1),
        EditionInfo("doc_02371", "L", claims_latest=True,
                    amendments=((76, 2007),), variant=1),
        EditionInfo("doc_00001", "L", variant=0),
    ])
    assert fam.ranked is True
    assert set(fam.current_doc_ids) == {"doc_00177", "doc_02371"}
    assert fam.superseded_doc_ids() == ["doc_00001"]
    assert fam.is_current("doc_00177") and not fam.is_current("doc_00001")


def test_equal_evidence_on_distinct_texts_stays_co_equal():
    fam = rank_family("fam", "L", [
        EditionInfo("a", "L", claims_latest=True, variant=0),
        EditionInfo("b", "L", claims_latest=True, variant=1),
    ])
    assert fam.ranked is False
    assert fam.current_doc_ids == []


def test_no_evidence_leaves_family_co_equal():
    """The Civil Code's copies carry no version marker; inventing an order
    would manufacture a "superseded" label the corpus does not support."""
    fam = rank_family("fam", "المدني", [
        EditionInfo("doc_00007", "L", variant=0),
        EditionInfo("doc_00239", "L", variant=1),
        EditionInfo("doc_02431", "L", variant=1),
    ])
    assert fam.ranked is False
    assert all(fam.is_current(d) for d in fam.doc_ids)
    assert fam.superseded_doc_ids() == []


def test_single_variant_family_is_not_ranked():
    """Three byte-identical copies all claiming latest — nothing to order."""
    fam = rank_family("fam", "الإجراءات الجنائية", [
        EditionInfo(d, "L", claims_latest=True, variant=0)
        for d in ("doc_00005", "doc_00167", "doc_02362")
    ])
    assert fam.ranked is False
    assert all(fam.is_current(d) for d in fam.doc_ids)


def test_registry_groups_and_round_trips(tmp_path):
    fam = rank_family("fam_006", "المرافعات", [
        EditionInfo("doc_00177", "L", claims_latest=True,
                    amendments=((76, 2007),), variant=1),
        EditionInfo("doc_00001", "L", variant=0),
    ])
    reg = EditionRegistry([fam])
    assert reg.same_family("doc_00177", "doc_00001")
    assert not reg.same_family("doc_00177", "doc_99999")
    assert reg.is_current("doc_00177") and not reg.is_current("doc_00001")
    # A document in no family is never called superseded.
    assert reg.is_current("doc_99999")

    path = tmp_path / "editions.json"
    reg.save(path)
    back = EditionRegistry.load(path)
    assert back.same_family("doc_00177", "doc_00001")
    assert not back.is_current("doc_00001")
    assert back.family_of("doc_00177").law_name == "المرافعات"


def test_missing_registry_file_is_empty_not_fatal(tmp_path):
    reg = EditionRegistry.load(tmp_path / "nope.json")
    assert reg.families == []
    assert reg.is_current("anything") is True
