"""Corpus audit — jurisdiction, duplicates, and edition-conflict detection.

The similarity tests encode two false-positive classes found by hand-verifying
flagged pairs: an inappropriate metric (token-set Jaccard scoring identical
text at 0.43) and article spans polluted with trailing table-of-contents
debris. Both silently inflated the conflict count.
"""

import pandas as pd

from arabic_legal_rag.corpus_audit import (
    _text_similarity,
    audit_duplicates,
    audit_jurisdiction,
    cluster_law_families,
    find_edition_conflicts,
)

ARTICLE_A = (
    "مادة 88 – تفقد الاموال العامة صفتها العامة بانهاء تخصيصها للمنفعة العامة . "
    "وينتهي التخصيص بمقتضى قانون او مرسوم او قرار من الوزير المختص او بالفعل ، "
    "او بانتهاء الغرض الذي من اجله خصصت تلك الاموال للمنفعة العامة . "
)
#: Same legal text, different trailing navigation debris — the real corpus case.
ARTICLE_A_WITH_TOC = ARTICLE_A + (
    "اضغط للرجوع للفهرس الرئيسي الكتاب الاول الالتزامات بوجه عام الباب الاول "
    "مصادر الالتزام الفصل الاول العقد الفصل الثاني الادارة المتفردة "
)
#: Genuinely different rule under the same article number.
ARTICLE_B_DIFFERENT = (
    "مادة 88 : تؤلف هيئة مفوضي الدولة من احد نواب رئيس المجلس رئيسا ومن عدد كاف "
    "من المستشارين والمستشارين المساعدين والنواب والمندوبين لدى المحكمة الادارية . "
)


def make_corpus(rows):
    columns = ["doc_id", "law_name", "text", "categories", "tokens"]
    if not rows:
        return pd.DataFrame(columns=columns)
    for i, r in enumerate(rows):
        r.setdefault("doc_id", f"doc_{i:05d}")
        r.setdefault("categories", [])
        r.setdefault("tokens", max(1, len(r["text"]) // 4))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Similarity — the two false-positive classes
# --------------------------------------------------------------------------


def test_identical_text_scores_high():
    assert _text_similarity(ARTICLE_A, ARTICLE_A) > 0.99


def test_orthographic_variants_are_not_a_conflict():
    """في vs فى is a spelling variant, not a different legal rule."""
    variant = ARTICLE_A.replace("في", "فى").replace("الذي", "الذى")
    assert _text_similarity(ARTICLE_A, variant) > 0.9


def test_trailing_toc_debris_does_not_create_a_false_conflict():
    """The article-88 bug: identical legal text, different appended navigation."""
    assert _text_similarity(ARTICLE_A, ARTICLE_A_WITH_TOC) > 0.9


def test_genuinely_different_rules_score_low():
    assert _text_similarity(ARTICLE_A, ARTICLE_B_DIFFERENT) < 0.5


def test_similarity_handles_empty_input():
    assert _text_similarity("", ARTICLE_A) == 0.0
    assert _text_similarity("", "") == 0.0


# --------------------------------------------------------------------------
# Jurisdiction
# --------------------------------------------------------------------------


def test_jurisdiction_flags_foreign_titles():
    corpus = make_corpus([
        {"law_name": "قانون العمل السعودي", "text": "نص"},
        {"law_name": "قانون المرافعات", "text": "نص"},
    ])
    audit = audit_jurisdiction(corpus)
    assert audit.n_docs_foreign == 1
    assert "قانون العمل السعودي" in audit.foreign_titles


def test_jurisdiction_counts_tokens_of_foreign_docs():
    corpus = make_corpus([
        {"law_name": "قانون العمل السعودي", "text": "نص", "tokens": 500},
        {"law_name": "قانون المرافعات", "text": "نص", "tokens": 900},
    ])
    assert audit_jurisdiction(corpus).n_tokens_foreign == 500


def test_jurisdiction_clean_corpus():
    corpus = make_corpus([{"law_name": "قانون المرافعات", "text": "نص"}])
    assert audit_jurisdiction(corpus).n_docs_foreign == 0


# --------------------------------------------------------------------------
# Duplicates
# --------------------------------------------------------------------------


def test_duplicates_detected():
    corpus = make_corpus([
        {"law_name": "أ", "text": ARTICLE_A},
        {"law_name": "ب", "text": ARTICLE_A},
        {"law_name": "ج", "text": ARTICLE_B_DIFFERENT},
    ])
    audit = audit_duplicates(corpus)
    assert audit.n_exact_duplicate_docs == 2
    assert audit.n_duplicate_clusters == 1


def test_no_duplicates_when_all_distinct():
    corpus = make_corpus([
        {"law_name": "أ", "text": ARTICLE_A},
        {"law_name": "ب", "text": ARTICLE_B_DIFFERENT},
    ])
    assert audit_duplicates(corpus).n_exact_duplicate_docs == 0


# --------------------------------------------------------------------------
# Law-family clustering and conflicts
# --------------------------------------------------------------------------


def test_clusters_group_related_titles():
    corpus = make_corpus([
        {"law_name": "قانون الخدمة العسكرية والوطنية", "text": "نص"},
        {"law_name": "قانون الخدمة العسكرية", "text": "نص"},
        {"law_name": "قانون الاسماء التجارية", "text": "نص"},
    ])
    clusters = cluster_law_families(corpus)
    grouped = {frozenset(c) for c in clusters}
    assert any(len(g) >= 2 for g in grouped)


def test_unrelated_titles_are_not_clustered():
    corpus = make_corpus([
        {"law_name": "قانون الاسماء التجارية", "text": "نص"},
        {"law_name": "قانون الخدمة العسكرية", "text": "نص"},
    ])
    assert cluster_law_families(corpus) == []


def build_multi_article(article_texts: dict[str, str]) -> str:
    return " ".join(f"مادة {n} {t}" for n, t in article_texts.items())


def test_conflict_detected_between_editions():
    doc_a = build_multi_article({
        "1": "حكم اول طويل بما يكفي لتجاوز الحد الادني المطلوب في هذا الفحص تماما .",
        "2": "على كل فرد من الذكور اتم الثلاثين من عمره عند نشر هذا القانون ان يتقدم .",
        "3": "حكم ثالث طويل بما يكفي لتجاوز الحد الادني المطلوب في هذا الفحص تماما .",
    })
    doc_b = build_multi_article({
        "1": "حكم اول طويل بما يكفي لتجاوز الحد الادني المطلوب في هذا الفحص تماما .",
        "2": "تشمل الخدمة العسكرية والوطنية اولا الخدمة العسكرية الالزامية العاملة .",
        "3": "حكم ثالث طويل بما يكفي لتجاوز الحد الادني المطلوب في هذا الفحص تماما .",
    })
    corpus = make_corpus([
        {"doc_id": "doc_a", "law_name": "قانون الخدمة العسكرية والوطنية", "text": doc_a},
        {"doc_id": "doc_b", "law_name": "قانون الخدمة العسكرية", "text": doc_b},
    ])
    families = find_edition_conflicts(corpus, cluster_law_families(corpus))
    conflicts = [c for f in families for c in f.conflicts]
    assert any(c.article_no == "2" for c in conflicts)
    # Articles 1 and 3 are identical and must not be reported.
    assert not any(c.article_no in {"1", "3"} for c in conflicts)


def test_identical_editions_report_no_conflicts():
    doc = build_multi_article({
        "1": "حكم اول طويل بما يكفي لتجاوز الحد الادني المطلوب في هذا الفحص تماما .",
        "2": "حكم ثان طويل بما يكفي لتجاوز الحد الادني المطلوب في هذا الفحص تماما .",
        "3": "حكم ثالث طويل بما يكفي لتجاوز الحد الادني المطلوب في هذا الفحص تماما .",
    })
    corpus = make_corpus([
        {"doc_id": "a", "law_name": "قانون الخدمة العسكرية والوطنية", "text": doc},
        {"doc_id": "b", "law_name": "قانون الخدمة العسكرية", "text": doc},
    ])
    families = find_edition_conflicts(corpus, cluster_law_families(corpus))
    assert all(not f.conflicts for f in families)


def test_documents_without_article_structure_are_skipped():
    corpus = make_corpus([
        {"doc_id": "a", "law_name": "قانون الخدمة العسكرية والوطنية", "text": "نص بلا مواد"},
        {"doc_id": "b", "law_name": "قانون الخدمة العسكرية", "text": "نص اخر بلا مواد"},
    ])
    assert find_edition_conflicts(corpus, cluster_law_families(corpus)) == []


def test_audit_on_empty_corpus():
    empty = make_corpus([])
    assert audit_jurisdiction(empty).n_docs_foreign == 0
    assert audit_duplicates(empty).n_exact_duplicate_docs == 0
    assert cluster_law_families(empty) == []
