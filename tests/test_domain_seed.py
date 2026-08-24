"""Domain-seed extraction — the fallback ground-truth source for non-criminal law.

Covers the two real bugs a live debugging session found: a decomposed-Unicode
hamza that silently zeroed out the personal-status domain, and Saudi labour law
sitting inside a corpus labelled Egyptian.
"""

import unicodedata

import pandas as pd
import pytest

from arabic_legal_rag.evaluation.domain_seed import (
    build_domain_seeds,
    classify_domain,
    extract_raw_spans,
    is_egyptian,
)

#: Each article body is kept comfortably above MIN_ARTICLE_CHARS (150) so the
#: span-length filter never masks a heading-detection bug in these tests.
CIVIL_PROCEDURE_TEXT = (
    "قانون المرافعات "
    "مادة 1 تسرى قوانين المرافعات علي ما لم يكن فصل فيه من الدعاوي او ما لم يكن "
    "تم من الاجراءات قبل تاريخ العمل بها ويستثني من ذلك القوانين المعدلة "
    "للاختصاص متي كان تاريخ العمل بها سابقا علي رفع الدعوي امام المحكمة المختصة "
    "وذلك مراعاة للقواعد العامة المقررة في هذا الشان طبقا لاحكام القانون . "
    "مادة 2 يكون الاختصاص بنظر الدعوي طبقا للقواعد المقررة في هذا القانون "
    "ولا يجوز الاتفاق علي مخالفتها الا في الاحوال التي ينص عليها القانون صراحة "
    "وبما لا يخل بالنظام العام او القواعد الاساسية للاختصاص القضائي المقرر . "
    "مادة 3 تختص المحكمة التي يقع في دائرتها موطن المدعي عليه بنظر الدعوي "
    "ما لم ينص القانون علي خلاف ذلك في احوال معينة يحددها المشرع صراحة "
    "مراعاة لظروف كل دعوي علي حدة وفقا للقواعد العامة المقررة قانونا . "
)

#: The domain-classification title, spelled out via codepoints rather than
#: typed literally. Editors and this very tool tend to silently normalise
#: pasted Arabic to one Unicode form or the other, which would make a typed
#: "decomposed" fixture untrustworthy — building it from ord values guarantees
#: the byte shape the test claims to exercise.
PERSONAL_STATUS_TITLE_PRECOMPOSED = "قوانين_الأحوال_الشخصية"
PERSONAL_STATUS_TITLE_DECOMPOSED = unicodedata.normalize(
    "NFD", PERSONAL_STATUS_TITLE_PRECOMPOSED
)


def make_corpus(rows: list[dict]) -> pd.DataFrame:
    columns = ["doc_id", "law_name", "text", "categories", "tokens"]
    if not rows:
        return pd.DataFrame(columns=columns)
    for i, r in enumerate(rows):
        r.setdefault("doc_id", f"doc_{i:05d}")
        r.setdefault("categories", [])
        r.setdefault("tokens", len(r["text"]) // 4)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# The Unicode bug
# --------------------------------------------------------------------------


def test_fixture_strings_actually_differ_at_the_byte_level():
    """Guards the guard: if this fails, the two fixtures below aren't testing
    what they claim to and every result here is meaningless."""
    assert PERSONAL_STATUS_TITLE_PRECOMPOSED != PERSONAL_STATUS_TITLE_DECOMPOSED
    assert len(PERSONAL_STATUS_TITLE_DECOMPOSED) > len(PERSONAL_STATUS_TITLE_PRECOMPOSED)


def test_classify_domain_handles_decomposed_hamza():
    """The exact corpus bug: bare alef + combining hamza (U+0654), not the
    precomposed hamza-alef (U+0623). Byte-different, visually identical."""
    assert classify_domain(PERSONAL_STATUS_TITLE_DECOMPOSED) == "personal_status"


def test_classify_domain_handles_precomposed_hamza():
    assert classify_domain(PERSONAL_STATUS_TITLE_PRECOMPOSED) == "personal_status"


def test_classify_domain_matches_underscore_joined_titles():
    assert classify_domain("قانون_المرافعات") == "civil_procedure"


def test_classify_domain_unmatched_title_returns_none():
    assert classify_domain("قانون الفضاء الخارجي") is None


def test_civil_regex_does_not_match_criminal_procedure():
    """'مدني' must not fire on unrelated titles containing similar substrings."""
    assert classify_domain("قانون الإجراءات الجنائية") is None


# --------------------------------------------------------------------------
# Jurisdiction filtering
# --------------------------------------------------------------------------


def test_is_egyptian_rejects_named_saudi_titles():
    assert not is_egyptian("قانون العمل السعودي")
    assert not is_egyptian("حقوق العاملين في النظام السعودي")


def test_is_egyptian_accepts_explicitly_egyptian_titles():
    assert is_egyptian("قانون رقم 12 لسنة 2003بإصدار قانون العمل المصرى")


def test_is_egyptian_accepts_unmarked_titles():
    """Absence of a foreign marker is treated as Egyptian — the corpus's default."""
    assert is_egyptian("قانون المرافعات")


# --------------------------------------------------------------------------
# Raw span extraction — independent of the production chunker
# --------------------------------------------------------------------------


def test_extract_raw_spans_finds_articles():
    spans = extract_raw_spans(CIVIL_PROCEDURE_TEXT)
    assert len(spans) == 3
    labels = [s[0] for s in spans]
    assert labels == ["1", "2", "3"]


def test_extract_raw_spans_requires_minimum_headings():
    """A document with only 1-2 headings might be a fragment, not a statute."""
    short = "مادة 1 نص وحيد قصير جدا في هذه الفقرة القانونية التجريبية هنا ."
    assert extract_raw_spans(short) == []


def test_extract_raw_spans_respects_length_bounds():
    tiny = "مادة 1 ملغاة . مادة 2 ملغاة . مادة 3 ملغاة . "
    spans = extract_raw_spans(tiny)
    # Each span is well under MIN_ARTICLE_CHARS and should be dropped.
    assert spans == []


def test_extract_raw_spans_does_not_use_segment_py_packing():
    """The independence property the module's docstring claims.

    Two adjacent short-ish articles must appear as separate raw spans here,
    even though the production article chunker would pack short articles into
    one chunk. Bodies are kept above MIN_ARTICLE_CHARS individually so the
    length filter itself doesn't merge or drop them.
    """
    spans = extract_raw_spans(CIVIL_PROCEDURE_TEXT)
    assert len(spans) == 3
    assert all(s[1].startswith("مادة") for s in spans)
    # Article 1's span must not swallow article 2's text.
    assert "مادة 2" not in spans[0][1]


# --------------------------------------------------------------------------
# End to end over a small synthetic corpus
# --------------------------------------------------------------------------


@pytest.fixture
def tiny_corpus() -> pd.DataFrame:
    return make_corpus([
        {"law_name": "قانون_المرافعات", "text": CIVIL_PROCEDURE_TEXT},
        {"law_name": "قانون العمل السعودي", "text": CIVIL_PROCEDURE_TEXT},  # foreign
        {"law_name": "قانون الإجراءات الجنائية", "text": CIVIL_PROCEDURE_TEXT},  # excluded domain
        {"law_name": "شيء غير مصنف", "text": CIVIL_PROCEDURE_TEXT},  # unclassified
    ])


def test_build_domain_seeds_excludes_criminal_law(tiny_corpus):
    seeds = build_domain_seeds(tiny_corpus)
    assert all("الجنائية" not in s.law_title and "العقوبات" not in s.law_title for s in seeds)


def test_build_domain_seeds_excludes_foreign_jurisdiction(tiny_corpus):
    seeds = build_domain_seeds(tiny_corpus)
    assert all("السعودي" not in s.law_title for s in seeds)


def test_build_domain_seeds_excludes_unclassified_titles(tiny_corpus):
    seeds = build_domain_seeds(tiny_corpus)
    assert all(s.law_title != "شيء غير مصنف" for s in seeds)


def test_build_domain_seeds_keeps_the_valid_document(tiny_corpus):
    seeds = build_domain_seeds(tiny_corpus)
    assert seeds  # the one legitimate row survives all filters
    assert all(s.domain == "civil_procedure" for s in seeds)
    assert all(s.law_title == "قانون_المرافعات" for s in seeds)


def test_build_domain_seeds_deduplicates_identical_documents():
    corpus = make_corpus([
        {"law_name": "قانون_المرافعات", "text": CIVIL_PROCEDURE_TEXT},
        {"law_name": "قانون_المرافعات", "text": CIVIL_PROCEDURE_TEXT},  # exact duplicate
    ])
    seeds = build_domain_seeds(corpus)
    assert len({s.doc_id for s in seeds}) == 1


def test_build_domain_seeds_on_empty_corpus():
    assert build_domain_seeds(make_corpus([])) == []
