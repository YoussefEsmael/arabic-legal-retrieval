"""Index hygiene — foreign-law removal and navigation-debris cleaning.

The central regression case is Civil Code article 1149: it contains the word
``رجوع`` in its ordinary legal sense (*recourse*), and an early token-based
filter scored that genuine article as 54% debris. Any change to the cleaning
patterns must leave it untouched.
"""

from dataclasses import dataclass, field

from arabic_legal_rag.hygiene import (
    apply_hygiene,
    clean_navigation_debris,
    has_navigation_debris,
    is_foreign_law,
)


@dataclass
class FakeChunk:
    text: str
    law_name: str = "قانون المرافعات"
    n_tokens: int = 100
    doc_id: str = "doc_1"
    chunk_id: str = "c1"


#: Real Civil Code article 1149 — uses رجوع to mean legal recourse.
ARTICLE_1149 = (
    "مادة 1149– للشركاء الذين اقتسموا عقارا ، حق امتياز عليه تامينا لما تخوله "
    "القسمة من حق في رجوع كل منهم على الاخرين بما فى ذلك حق المطالبة بمعدل القسمة . "
    "ويجب ان يقيد هذا الامتياز وفقا لاحكام القانون المقررة في هذا الشان ."
)

#: Real article with a trailing scraped navigation artifact.
ARTICLE_WITH_DEBRIS = (
    "مادة 3 ينشر هذا القرار في الوقائع المصرية, ويعمل به من اليوم التالي لتاريخ "
    "نشره. صدر في 6/3/2000 وزير العدل المستشار/ فاروق سيف النصر "
    "اضغط لل خروج اضغط لل خروج رجوع للفهرس"
)

PURE_DEBRIS = (
    "رجوع للفهرس رجوع للفهرس رجوع للفهرس اضغط للخروج النهائي رجوع للفهرس "
    "اضغط للرجوع لقائمة اعادة"
)


# --------------------------------------------------------------------------
# The regression case
# --------------------------------------------------------------------------


def test_legitimate_ruju_is_never_treated_as_debris():
    """رجوع alone means 'recourse' — a real legal term, not navigation."""
    result = clean_navigation_debris(ARTICLE_1149)
    assert not result.changed
    assert result.text == ARTICLE_1149
    assert "رجوع" in result.text


def test_article_1149_not_flagged_as_containing_debris():
    assert not has_navigation_debris(ARTICLE_1149)


def test_only_the_full_navigation_phrase_matches():
    assert has_navigation_debris("رجوع للفهرس")
    assert not has_navigation_debris("حق في رجوع كل منهم على الاخرين")


# --------------------------------------------------------------------------
# Cleaning preserves legal content
# --------------------------------------------------------------------------


def test_cleaning_preserves_the_legal_text():
    result = clean_navigation_debris(ARTICLE_WITH_DEBRIS)
    assert result.changed
    assert "ينشر هذا القرار في الوقائع المصرية" in result.text
    assert "فاروق سيف النصر" in result.text
    assert "اضغط" not in result.text
    assert "للفهرس" not in result.text


def test_cleaning_reports_what_it_removed():
    result = clean_navigation_debris(ARTICLE_WITH_DEBRIS)
    assert result.n_removals >= 2
    assert result.chars_removed > 0


def test_clean_text_is_unchanged():
    clean = "مادة 22 تتولى غرفة العمليات تشكيل مجموعة عمل لمواجهة الكارثة البيئية ."
    result = clean_navigation_debris(clean)
    assert not result.changed
    assert result.text == clean


def test_empty_input():
    assert clean_navigation_debris("").n_removals == 0


def test_no_double_spaces_left_behind():
    result = clean_navigation_debris(ARTICLE_WITH_DEBRIS)
    assert "  " not in result.text


# --------------------------------------------------------------------------
# Foreign jurisdiction
# --------------------------------------------------------------------------


def test_foreign_law_detected():
    assert is_foreign_law("قانون العمل السعودي")
    assert is_foreign_law("اجور المعارين الى ليبيا")


def test_egyptian_law_not_flagged():
    assert not is_foreign_law("قانون المرافعات")
    assert not is_foreign_law("قانون رقم 12 لسنة 2003بإصدار قانون العمل المصرى")


# --------------------------------------------------------------------------
# End-to-end
# --------------------------------------------------------------------------


def test_apply_hygiene_removes_foreign_keeps_egyptian():
    chunks = [
        FakeChunk(ARTICLE_1149, law_name="القانون المدني"),
        FakeChunk("نص عن العمل", law_name="قانون العمل السعودي"),
        FakeChunk("نص اخر", law_name="قانون المرافعات"),
    ]
    kept, indices, report = apply_hygiene(chunks)
    assert report.n_foreign_removed == 1
    assert len(kept) == 2
    assert indices == [0, 2]
    assert all(not is_foreign_law(c.law_name) for c in kept)


def test_apply_hygiene_cleans_without_deleting():
    chunks = [FakeChunk(ARTICLE_WITH_DEBRIS, law_name="قانون الخلع")]
    kept, indices, report = apply_hygiene(chunks)
    assert len(kept) == 1, "a real article must survive cleaning"
    assert report.n_debris_cleaned == 1
    assert report.n_foreign_removed == 0
    assert "اضغط" not in kept[0].text


def test_apply_hygiene_drops_chunks_that_were_pure_debris():
    chunks = [FakeChunk(PURE_DEBRIS, law_name="موسوعة المواعيد")]
    kept, indices, report = apply_hygiene(chunks)
    assert report.n_emptied_removed == 1
    assert kept == []


def test_repeated_navigation_runs_leave_no_orphan_fragments():
    """Regression: a phrase pattern's trailing group could swallow the رجوع of
    the *next* 'رجوع للفهرس', stranding a bare 'للفهرس' in the output."""
    text = (
        "مادة 5 نص قانوني حقيقي طويل بما يكفي ليبقى بعد التنظيف تماما وبدون مشاكل . "
        "اضغط للرجوع لقائمة اعادة رجوع للفهرس رجوع للفهرس اضغط للخروج النهائي رجوع للفهرس"
    )
    result = clean_navigation_debris(text)
    assert "للفهرس" not in result.text
    assert "اضغط" not in result.text
    assert "نص قانوني حقيقي" in result.text


def test_scraped_toc_dump_is_dropped_not_kept_as_fragment():
    """The موسوعة المواعيد case: 1,978 chars of navigation runs around a few
    junk tokens must not survive as a 43-character fragment."""
    text = "(مادة 26 — تابع) الفرعون 122 1 ..1 " + ("رجوع للفهرس " * 60)
    chunks = [FakeChunk(text, law_name="موسوعة المواعيد")]
    kept, _, report = apply_hygiene(chunks)
    assert report.n_emptied_removed == 1
    assert kept == []


def test_kept_indices_allow_vector_filtering():
    """The mapping that makes re-embedding avoidable for untouched chunks."""
    chunks = [
        FakeChunk("نص واحد سليم", law_name="قانون المرافعات"),
        FakeChunk("نص", law_name="قانون العمل السعودي"),
        FakeChunk("نص ثالث سليم", law_name="قانون الإثبات"),
    ]
    kept, indices, _ = apply_hygiene(chunks)
    assert indices == [0, 2]
    assert [chunks[i].text for i in indices] == [c.text for c in kept]


def test_hygiene_on_empty_list():
    kept, indices, report = apply_hygiene([])
    assert kept == [] and indices == []
    assert report.n_chunks_after == 0
