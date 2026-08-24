"""Morphological collapsing modes for the lexical arm.

Four arms exist so the choice can be measured rather than argued: ``none``,
``prefix`` (the long-standing default), ``root``, and ``lemma`` (CAMeL Tools,
precomputed offline).
"""

import pytest

from arabic_legal_rag.arabic import (
    light_stem,
    load_lemma_map,
    normalize_light,
    root_stem,
    tokenize,
)


# --------------------------------------------------------------------------
# Mode plumbing
# --------------------------------------------------------------------------


def test_mode_defaults_preserve_old_behaviour():
    text = "القانون المدني ينظم العقوبات المقررة"
    assert tokenize(text) == tokenize(text, mode="prefix")
    assert tokenize(text, stem=False) == tokenize(text, mode="none")


def test_none_mode_does_not_strip_the_article():
    tokens = tokenize("القانون", mode="none")
    assert any(t.startswith("ال") for t in tokens)


def test_prefix_mode_strips_the_article():
    assert "قانون" in tokenize("القانون", mode="prefix")


def test_all_modes_return_tokens():
    text = "يعاقب بالحبس كل من ارتكب جريمة السرقة المنصوص عليها"
    for mode in ("none", "prefix", "root", "lemma"):
        assert tokenize(text, mode=mode), f"{mode} produced nothing"


def test_unknown_mode_falls_back_without_crashing():
    assert tokenize("القانون المدني", mode="banana")


# --------------------------------------------------------------------------
# root mode — the aggressive arm
# --------------------------------------------------------------------------


def test_root_mode_merges_what_prefix_mode_separates():
    """The documented trade-off, asserted rather than assumed.

    Goes through ``tokenize`` because ``root_stem`` expects text that has
    already passed ``normalize_aggressive`` (which folds ة to ه).
    """
    assert tokenize("عقوبة", mode="prefix") != tokenize("عقوبات", mode="prefix")
    assert tokenize("عقوبة", mode="root") == tokenize("عقوبات", mode="root")


def test_root_stem_guards_short_words():
    """Stripping must never reduce a token below three characters."""
    for word in ["حكم", "مال", "دين", "حق"]:
        assert len(root_stem(word)) >= 3 or root_stem(word) == word


def test_root_stem_is_idempotent():
    for word in ["العقوبات", "المحاكمات", "اجراءات", "محاكم"]:
        once = root_stem(word)
        assert root_stem(once) == once, f"{word} -> {once} -> {root_stem(once)}"


def test_root_stem_does_not_mistake_stem_letters_for_clitics():
    """Regression: 'محاكم' (courts) lost its ending to a pronoun-suffix rule."""
    assert root_stem("محاكم") == "محاكم"


# --------------------------------------------------------------------------
# lemma mode — CAMeL, precomputed
# --------------------------------------------------------------------------


def test_lemma_map_loads():
    """Absent map must degrade gracefully, not raise."""
    assert isinstance(load_lemma_map(), dict)


@pytest.mark.skipif(not load_lemma_map(), reason="lemma_map.json not built")
def test_lemma_unifies_singular_and_broken_plural():
    """قوانين and القانون should share a key — the gain lemmatisation offers."""
    assert set(tokenize("قوانين", mode="lemma")) == set(tokenize("القانون", mode="lemma"))


@pytest.mark.skipif(not load_lemma_map(), reason="lemma_map.json not built")
def test_lemma_unifies_verb_conjugations():
    assert set(tokenize("يعاقب", mode="lemma")) == set(tokenize("عوقب", mode="lemma"))


@pytest.mark.skipif(not load_lemma_map(), reason="lemma_map.json not built")
def test_lemma_merges_the_distinction_prefix_mode_protects():
    """Documents the cost side: عقوبة/عقوبات collapse under lemmatisation.

    Pinned as a test because it is the exact reason prefix-only was chosen, and
    the ablation exists to decide whether that reason survives measurement.
    """
    merged = set(tokenize("عقوبة", mode="lemma")) == set(tokenize("عقوبات", mode="lemma"))
    separate = set(tokenize("عقوبة", mode="prefix")) != set(tokenize("عقوبات", mode="prefix"))
    assert merged and separate


@pytest.mark.skipif(not load_lemma_map(), reason="lemma_map.json not built")
def test_unresolved_forms_fall_back_rather_than_vanish():
    """11% of the vocabulary has no CAMeL analysis; those tokens must survive."""
    nonsense = "زقنطوريةش"
    assert nonsense not in load_lemma_map()
    assert tokenize(nonsense, mode="lemma")


@pytest.mark.skipif(not load_lemma_map(), reason="lemma_map.json not built")
def test_lemma_mode_still_matches_digits():
    tokens = tokenize("قانون رقم 25 لسنة 1920", mode="lemma")
    assert "25" in tokens and "1920" in tokens


# --------------------------------------------------------------------------
# Cross-environment consistency
# --------------------------------------------------------------------------


@pytest.mark.skipif(not load_lemma_map(), reason="lemma_map.json not built")
def test_lemma_map_keys_are_light_normalised():
    """The map is built in the `camel` env by a *duplicated* copy of
    ``normalize_light``. If the two drift, keys stop matching at query time and
    lemmatisation silently degrades to the fallback path — so pin it."""
    sample = [k for k in list(load_lemma_map())[:400] if k]
    assert sample
    mismatched = [k for k in sample if normalize_light(k) != k]
    assert not mismatched, f"map keys are not light-normalised: {mismatched[:5]}"
