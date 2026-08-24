"""Arabic text normalisation and tokenisation for lexical retrieval.

Why this file exists at all: BM25 on raw Arabic is close to useless. The same
word appears as ``إجراءات`` / ``اجراءات`` / ``الإجراءات``, diacritics are
inconsistent across the corpus, and article numbers show up as both Western
(``25``) and Arabic-Indic (``٢٥``) digits. A query for "المادة 25" must match a
document that wrote "المادة ٢٥". Folding all of that *before* tokenising is what
makes the sparse arm of the hybrid retriever pull its weight — and article/law
numbers are precisely the queries where dense embeddings are weakest.

Deliberately dependency-free (no camel-tools / pyarabic): the transformations we
need are unambiguous character-level folds, and keeping this pure stdlib means
the HF Space image stays small.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Iterable

# --------------------------------------------------------------------------
# Character classes
# --------------------------------------------------------------------------

#: Harakat (fatha, damma, kasra, sukun, shadda, tanwin) + superscript alef.
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
#: Tatweel / kashida — pure typography, carries no meaning.
_TATWEEL = re.compile(r"ـ+")

#: Alef forms -> bare alef. Legal text is wildly inconsistent about hamza.
_ALEF = re.compile(r"[آأإٱٲٳ]")
#: Alef maqsura -> yaa (Egyptian typing convention drops the dots).
_YAA = re.compile(r"ى")
#: Taa marbuta -> haa (same reason).
_HAA = re.compile(r"ة")
#: Waw/yaa carrying hamza -> bare form.
_WAW = re.compile(r"ؤ")
_HAMZA_YAA = re.compile(r"ئ")

#: Arabic-Indic (٠-٩) and Eastern Arabic-Indic (۰-۹) digits.
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

#: Anything that is neither Arabic letter, Latin letter, nor digit.
_NON_TOKEN = re.compile(r"[^ء-غف-ي0-9a-zA-Z]+")

_WS = re.compile(r"[ \t ‏‎]+")
_MULTI_NL = re.compile(r"\n{3,}")

#: Function words that dominate legal Arabic and carry no retrieval signal.
#: Kept intentionally short — over-aggressive stopword lists strip meaning from
#: legal phrases ("من" matters in "من تاريخ").
ARABIC_STOPWORDS = frozenset(
    """
    في من على الى الي عن مع او ام لا ما اذا كان كانت يكون تكون هذا هذه ذلك تلك
    التي الذي الذين اللاتي كل بعض غير بين قد لم لن ثم حتى حتي عند لدى لدي هو هي
    وهو وهي به بها له لها فيه فيها منه منها عليه عليها اليه اليها
    """.split()
)


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text)


def normalize_digits(text: str) -> str:
    """Fold Arabic-Indic and Eastern Arabic-Indic digits to ASCII."""
    return text.translate(_ARABIC_INDIC)


def normalize_light(text: str) -> str:
    """Normalisation safe for *display and embedding*.

    Fixes encoding-level noise (Unicode form, tatweel, diacritics, whitespace)
    but preserves hamza and taa marbuta, because bge-m3 was trained on natural
    Arabic orthography and destroying it hurts the dense arm. Use this for text
    that a human or the LLM will read.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _TATWEEL.sub("", text)
    text = strip_diacritics(text)
    text = text.replace("‏", "").replace("‎", "").replace("­", "")
    text = _WS.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def normalize_aggressive(text: str) -> str:
    """Normalisation for *lexical matching only* (BM25 keys).

    Additionally folds alef/yaa/taa-marbuta/hamza variants and digits. Lossy by
    design — never show the output of this function to a user.
    """
    text = normalize_light(text).lower()
    text = _ALEF.sub("ا", text)
    text = _YAA.sub("ي", text)
    text = _HAA.sub("ه", text)
    text = _WAW.sub("و", text)
    text = _HAMZA_YAA.sub("ي", text)
    text = text.replace("ء", "")  # standalone hamza
    return normalize_digits(text)


_AL_PREFIX = re.compile(r"^(?:وال|بال|كال|فال|لل|ال)(?=.{3,})")
_CONJ_PREFIX = re.compile(r"^(?:و|ف|ب|ك|ل)(?=.{4,})")


def light_stem(token: str) -> str:
    """Strip the definite article and single-letter clitics.

    A full Arabic stemmer would also strip suffixes, but legal terms are
    frequently distinguished by their suffixes (``عقوبة`` vs ``عقوبات``), so we
    stop at prefixes. The length guards prevent mangling short words.
    """
    token = _AL_PREFIX.sub("", token, count=1)
    if len(token) >= 5:
        token = _CONJ_PREFIX.sub("", token, count=1)
    return token


#: How aggressively surface forms are collapsed before BM25 indexing.
#:
#: ``none``       normalisation only, no morphological collapsing.
#: ``prefix``     strip the definite article and single-letter clitics. Default.
#: ``root``       Tashaphyne-style light root stemming (prefix *and* suffix).
#: ``lemma``      map to the CAMeL Tools lemma (see ``scripts/19_build_lemma_map.py``).
MorphMode = str

_LEMMA_MAP: dict[str, str] | None = None


def load_lemma_map(force: bool = False) -> dict[str, str]:
    """Load the precomputed surface-form -> lemma map, or an empty map.

    Built offline by CAMeL Tools in a separate conda environment, because
    CAMeL pins ``numpy<2`` / ``transformers==4.43.4`` and installing it beside
    torch 2.6.0+cu124 would break the index pipeline. The map crosses that
    boundary as plain JSON, so lemmatisation costs nothing at runtime beyond a
    dict lookup — and each surface form is analysed once rather than per query.
    """
    global _LEMMA_MAP
    if _LEMMA_MAP is not None and not force:
        return _LEMMA_MAP

    from . import config as C

    path = C.PROCESSED_DIR / "lemma_map.json"
    if path.exists():
        _LEMMA_MAP = json.loads(path.read_text(encoding="utf-8"))
    else:
        _LEMMA_MAP = {}
    return _LEMMA_MAP


def tokenize(
    text: str,
    *,
    stem: bool = True,
    drop_stopwords: bool = True,
    mode: MorphMode | None = None,
) -> list[str]:
    """Tokenise for BM25.

    ``mode`` selects how surface forms are collapsed; when omitted it follows
    ``stem`` for backwards compatibility (``True`` -> ``prefix``).

    Note ``lemma`` mode tokenises the *lightly* normalised text — hamza and taa
    marbuta intact — because the morphological analyser was trained on natural
    orthography and the aggressive folds degrade its analyses. The resulting
    lemma is aggressively normalised afterwards so keys stay comparable across
    modes.
    """
    if mode is None:
        mode = "prefix" if stem else "none"

    if mode == "lemma":
        lemmas = load_lemma_map()
        surface_tokens = [t for t in _NON_TOKEN.split(normalize_light(text)) if t]
        tokens = []
        for tok in surface_tokens:
            mapped = lemmas.get(tok)
            # Unresolved forms (11% of the vocabulary) fall back to prefix
            # stripping rather than being dropped — a missing analysis should
            # degrade the token, not delete it.
            tokens.append(
                normalize_aggressive(mapped) if mapped
                else light_stem(normalize_aggressive(tok))
            )
        if drop_stopwords:
            tokens = [t for t in tokens if t not in ARABIC_STOPWORDS]
        return [t for t in tokens if len(t) > 1 or t.isdigit()]

    normalized = normalize_aggressive(text)
    tokens = [t for t in _NON_TOKEN.split(normalized) if t]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in ARABIC_STOPWORDS]

    if mode == "prefix":
        tokens = [light_stem(t) for t in tokens]
    elif mode == "root":
        tokens = [root_stem(t) for t in tokens]

    return [t for t in tokens if len(t) > 1 or t.isdigit()]


#: Suffixes stripped by ``root_stem``, longest first.
#:
#: Restricted to **number and gender markers**. Pronoun clitics (كم، هم، ها، نا)
#: were deliberately removed after they over-stripped: ``محاكم`` (courts) became
#: ``محا`` because the trailing ``كم`` was read as the possessive "your". They
#: are indistinguishable from stem-final letters without morphological
#: analysis — which is precisely what the ``lemma`` mode uses CAMeL for.
#:
#: Applied *after* ``normalize_aggressive``, so ة has already folded to ه.
_SUFFIXES = ("ات", "ون", "ين", "ان", "يه", "ه", "ي")


def root_stem(token: str) -> str:
    """Aggressive light stemming: strip prefixes *and* suffixes.

    Included as an ablation arm, not because it is expected to win. Arabic is
    templatic, so suffix stripping merges words that legal text distinguishes —
    ``عقوبة`` (a penalty) and ``عقوبات`` (penalties, as in قانون العقوبات, the
    Penal Code) collapse together. Whether that costs or gains recall is an
    empirical question this mode exists to answer.
    """
    token = light_stem(token)
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def arabic_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Arabic. Used in data QA."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    arabic = sum(1 for c in letters if "؀" <= c <= "ۿ")
    return arabic / len(letters)


# --------------------------------------------------------------------------
# Arabic numerals written as words — legal text mixes these with digits
# --------------------------------------------------------------------------

_ORDINAL_WORDS: dict[str, int] = {
    "الاولى": 1, "الاولي": 1, "الأولى": 1, "اولى": 1, "الاول": 1, "الأول": 1,
    "الثانية": 2, "الثاني": 2, "الثالثة": 3, "الثالث": 3,
    "الرابعة": 4, "الرابع": 4, "الخامسة": 5, "الخامس": 5,
    "السادسة": 6, "السادس": 6, "السابعة": 7, "السابع": 7,
    "الثامنة": 8, "الثامن": 8, "التاسعة": 9, "التاسع": 9,
    "العاشرة": 10, "العاشر": 10,
}


def ordinal_word_to_int(word: str) -> int | None:
    """Map an Arabic ordinal word (``الثالثة``) to an int, or None."""
    return _ORDINAL_WORDS.get(normalize_light(word))


def join_tokens(tokens: Iterable[str]) -> str:
    return " ".join(tokens)
