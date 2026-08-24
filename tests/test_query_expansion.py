"""Query-side transformations, and the filters that make them safe.

Every filter here encodes an output actually observed from Qwen2.5 during the
smoke test on three real eval questions. Without them the transformations
degrade retrieval rather than improving it.
"""

from __future__ import annotations

from arabic_legal_rag.retrieval.query_expansion import (
    Expansion,
    ExpansionCache,
    _is_usable_arabic,
    _parse_paraphrases,
    expand,
    names_article_number,
    paraphrases,
)

NATURAL = "ما الذي يحدث إذا لم يدفع المستأجر الأجرة في موعدها؟"
LOOKUP = "ماذا تنص عليه المادة 71 من قانون الإجراءات الجنائية؟"


class FakeLLM:
    model = "fake"

    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def generate(self, *a, **k):
        self.calls += 1
        class R:
            pass
        r = R()
        r.text = self.text
        return r


# --- article-number gating -------------------------------------------------

def test_article_lookups_are_detected():
    assert names_article_number(LOOKUP)
    assert names_article_number("انظر الماده رقم 317")
    assert not names_article_number(NATURAL)


def test_hyde_leaves_article_lookups_untouched():
    """The model does not know what article 71 says; asked, it invented a
    passage about sentencing. Lookups already score 0.705 on exact tokens."""
    llm = FakeLLM("نص مخترع تماما عن موضوع اخر لا علاقة له بالسؤال المطروح هنا")
    exp = expand(LOOKUP, "hyde", llm=llm)
    assert exp.variants == [LOOKUP]
    assert llm.calls == 0, "no generation should even be attempted"


def test_hyde_transforms_natural_questions():
    passage = (
        "يلتزم المستأجر بأداء الأجرة في المواعيد المتفق عليها، وإلا جاز للمؤجر "
        "طلب الإخلاء وفقا للإجراءات المقررة قانونا."
    )
    llm = FakeLLM(passage)
    exp = expand(NATURAL, "hyde", llm=llm)
    assert exp.variants != [NATURAL]
    assert "المستأجر" in exp.variants[0]


# --- script filtering ------------------------------------------------------

def test_chinese_code_switching_is_rejected():
    """Observed verbatim: the model answered a paraphrase request in Chinese."""
    assert not _is_usable_arabic("请注意，您要求的第三种表述似乎被截断了")
    assert not _is_usable_arabic("المادة الثالث十一")


def test_plain_arabic_is_accepted():
    assert _is_usable_arabic(NATURAL)


def test_paraphrase_parsing_drops_foreign_and_assertions():
    original = "ماذا تنص عليه المادة 71؟"
    raw = "\n".join([
        "- ما هو تفسير المادة 71؟",
        "- 请注意，这是中文的回答内容不应该出现",
        "- تحدد المادة 71 أحكام الإفراج المؤقت عن المتهم وشروطه وإجراءاته "
        "المفصلة على النحو الذي يقرره القانون في هذا الشأن بشكل مطول جدا",
    ])
    out = _parse_paraphrases(raw, original)
    assert len(out) == 1
    assert out[0] == "ما هو تفسير المادة 71؟"


def test_fullwidth_question_mark_is_normalised():
    out = _parse_paraphrases("- كيف يتم تطبيق المادة الثالثة في القانون？", "س" * 20)
    assert out and out[0].endswith("؟")


# --- multiquery contract ---------------------------------------------------

def test_original_query_is_always_kept_first():
    """A paraphrase can drift; losing the user's real wording would trade a
    known query for several guesses."""
    llm = FakeLLM("- صياغة بديلة للسؤال الاصلي بالعربية الفصحى تماما")
    out = paraphrases(NATURAL, llm, None, n=3)
    assert out[0] == NATURAL
    assert len(out) >= 2


def test_generation_failure_degrades_to_the_plain_query():
    class Boom:
        model = "fake"
        def generate(self, *a, **k):
            raise RuntimeError("ollama down")

    assert paraphrases(NATURAL, Boom(), None) == [NATURAL]
    assert expand(NATURAL, "hyde", llm=Boom()).variants == [NATURAL]


def test_no_llm_means_passthrough():
    exp = expand(NATURAL, "hyde", llm=None)
    assert exp.kind == "none" and exp.variants == [NATURAL]


def test_unknown_transform_is_rejected_loudly():
    import pytest

    with pytest.raises(ValueError):
        expand(NATURAL, "telepathy", llm=FakeLLM("x"))


# --- cache -----------------------------------------------------------------

def test_cache_round_trips_and_avoids_regeneration(tmp_path):
    cache = ExpansionCache(tmp_path / "exp.json")
    llm = FakeLLM("- صياغة بديلة للسؤال الاصلي بالعربية الفصحى تماما")
    first = paraphrases(NATURAL, llm, cache, n=3)
    assert llm.calls == 1
    again = paraphrases(NATURAL, llm, cache, n=3)
    assert again == first
    assert llm.calls == 1, "second call must be served from cache"

    cache.save()
    reloaded = ExpansionCache(tmp_path / "exp.json")
    assert reloaded.get("multiquery", "fake", NATURAL, 3) == first


def test_cache_separates_kinds_and_models(tmp_path):
    cache = ExpansionCache(tmp_path / "exp.json")
    cache.put("hyde", "a", NATURAL, 1, ["x"])
    assert cache.get("multiquery", "a", NATURAL, 1) is None
    assert cache.get("hyde", "b", NATURAL, 1) is None
    assert cache.get("hyde", "a", NATURAL, 1) == ["x"]


# --- article-number drift in paraphrases -----------------------------------

def test_paraphrases_that_change_the_article_number_are_dropped():
    """Observed: a question about المادة 31 produced paraphrases naming
    الفصل الثالث عشر (chapter 13) and المادة الثلاثين (article 30). Fusing over
    those retrieves provisions the user never asked about."""
    from arabic_legal_rag.retrieval.query_expansion import enforce_article_consistency

    original = "اشرح لي مضمون المادة رقم 31 من قانون الإجراءات الجنائية."
    kept = enforce_article_consistency(original, [
        original,
        "توضيح محتوى المادة 31 من قانون الإجراءات الجنائية.",
        "شرح مضمون الفصل الثالث عشر من قانون الإجراءات الجنائية.",
        "إيضاح بنود المادة الثلاثين من قانون الإجراءات الجنائية.",
    ])
    assert kept == [original, "توضيح محتوى المادة 31 من قانون الإجراءات الجنائية."]


def test_spelled_out_numbers_are_dropped_not_parsed():
    """الثالثة (3) and الثلاثين (30) differ by one letter — exactly where the
    drift happened — so unverifiable rewrites are dropped rather than guessed."""
    from arabic_legal_rag.retrieval.query_expansion import enforce_article_consistency

    original = "ما حكم المادة 3 في قانون الإجراءات الجنائية؟"
    kept = enforce_article_consistency(original, [
        original, "ما هو تفسير المادة الثالثة من قانون الإجراءات الجنائية؟",
    ])
    assert kept == [original]


def test_natural_questions_are_not_number_filtered():
    from arabic_legal_rag.retrieval.query_expansion import enforce_article_consistency

    kept = enforce_article_consistency(NATURAL, [NATURAL, "صيغة أ", "صيغة ب"])
    assert len(kept) == 3


def test_original_survives_even_if_every_paraphrase_drifts():
    from arabic_legal_rag.retrieval.query_expansion import enforce_article_consistency

    original = "ماذا تنص المادة 71؟"
    kept = enforce_article_consistency(original, [original, "المادة 99؟", "المادة 12؟"])
    assert kept == [original]
