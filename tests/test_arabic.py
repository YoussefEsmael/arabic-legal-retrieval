"""Arabic normalisation — the folds that make BM25 work at all."""

from arabic_legal_rag.arabic import (
    arabic_ratio,
    light_stem,
    normalize_aggressive,
    normalize_digits,
    normalize_light,
    strip_diacritics,
    tokenize,
)


def test_strips_diacritics_and_tatweel():
    assert strip_diacritics("الْمَادَّة") == "المادة"
    assert normalize_light("قــــانون") == "قانون"


def test_light_normalisation_preserves_orthography():
    # Hamza and taa marbuta survive — bge-m3 was trained on natural Arabic.
    out = normalize_light("إجراءات المادة")
    assert "إ" in out and "ة" in out


def test_aggressive_normalisation_folds_variants():
    # The same word written four ways must collapse to one key.
    forms = ["إجراءات", "اجراءات", "أجراءات", "آجراءات"]
    keys = {normalize_aggressive(f) for f in forms}
    assert len(keys) == 1


def test_taa_marbuta_and_alef_maqsura_folded():
    assert normalize_aggressive("مادة") == normalize_aggressive("ماده")
    assert normalize_aggressive("علي") == normalize_aggressive("على")


def test_arabic_indic_digits_folded():
    assert normalize_digits("المادة ٢٥ لسنة ١٩٢٠") == "المادة 25 لسنة 1920"
    # The whole point: a query with Western digits must key-match Arabic-Indic text.
    assert normalize_aggressive("مادة ٢٥") == normalize_aggressive("مادة 25")


def test_light_stem_strips_definite_article_only():
    assert light_stem("القانون") == "قانون"
    assert light_stem("والقانون") == "قانون"
    # Suffixes are meaning-bearing in legal Arabic and must survive.
    assert light_stem("عقوبات") != light_stem("عقوبة")


def test_light_stem_guards_short_words():
    # Stripping "ال" off a 3-letter word would destroy it.
    assert light_stem("الي") == "الي"


def test_tokenize_drops_stopwords_and_punctuation():
    tokens = tokenize("تجب النفقة للزوجة على زوجها من تاريخ العقد .")
    assert "على" not in tokens and "من" not in tokens
    assert "." not in tokens
    assert any("نفق" in t for t in tokens)


def test_tokenize_keeps_digits():
    assert "25" in tokenize("قانون رقم 25 لسنة 1920")
    assert "1920" in tokenize("قانون رقم ٢٥ لسنة ١٩٢٠")


def test_arabic_ratio():
    assert arabic_ratio("قانون مصري") == 1.0
    assert arabic_ratio("hello world") == 0.0
    assert arabic_ratio("") == 0.0
