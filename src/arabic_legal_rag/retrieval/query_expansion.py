"""Query-side transformations: HyDE and multi-query paraphrasing.

## The problem these attack

The failure analysis split the eval set by what the query names:

    names neither law nor article ("natural")   n=97   recall@1 0.567
    names the law only                          n=56   recall@1 0.750
    names law + article number                  n=44   recall@1 0.705

Natural questions are the weak half, and the reason is register, not retrieval:
a user writes *"ما الذي يحدث إذا لم يدفع المستأجر الأجرة؟"* while the governing
article reads *"يلتزم المستأجر بأداء الأجرة في المواعيد المتفق عليها..."*. Same
subject, different vocabulary — nothing lexical to match on, and an embedding of
a short colloquial question sits some distance from an embedding of formal
statutory prose.

Both transformations here move the *query* toward the corpus's register rather
than moving the corpus toward the query.

``hyde``
    Draft a hypothetical answer in statute style and embed **that**. The
    hypothetical is usually wrong on specifics and right on vocabulary, which is
    all the dense arm needs.

``multiquery``
    Paraphrase the question several ways, retrieve for each, fuse the ranked
    lists. Where HyDE bets on one register shift, this spreads the bet.

## Two deliberate constraints

**The hypothetical passage feeds the dense arm only; BM25 keeps the original
question.** A generated passage invents article numbers, and injecting a
hallucinated "المادة 47" into lexical search would pull confidently wrong
provisions — precisely the cross-law-collision failure that
``priors.citation_match`` exists to suppress. Dense retrieval degrades gently on
a wrong specific; BM25 does not.

**The cross-encoder always scores the original question.** Reranking a candidate
against a hypothetical answer would ask "does this chunk resemble something the
generator made up", which is not the question being answered. The transformation
belongs to candidate *generation*, not to judging.

## Why results are cached

Expansion is an LLM call per query. Caching keeps a 197-question eval
reproducible, makes re-runs free, and — on a 6GB card — lets generation finish
and release the GPU before the cross-encoder needs it, instead of the two
fighting over VRAM.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .. import config as C
from ..arabic import normalize_light

DEFAULT_CACHE = C.PROCESSED_DIR / "query_expansions.json"

#: Keep the hypothetical short. It is a register sample, not an answer — and a
#: long generation drifts into invented specifics that dilute the embedding.
HYDE_MAX_TOKENS = 160
PARAPHRASE_MAX_TOKENS = 200
DEFAULT_N_PARAPHRASES = 3

_HYDE_SYSTEM = (
    "أنت خبير في القانون المصري. اكتب نصاً قانونياً موجزاً بأسلوب مواد القوانين "
    "المصرية يجيب عن السؤال المطروح."
)

#: Explicitly forbids article/law numbers. The model does not know them and will
#: invent them, and an invented number embedded into the query representation is
#: an actively misleading signal.
_HYDE_PROMPT = (
    "السؤال: {question}\n\n"
    "اكتب فقرة واحدة قصيرة (٢-٤ جمل) بصياغة تشريعية رسمية كما لو كانت نص مادة "
    "من قانون مصري تعالج هذا الموضوع.\n"
    "- استخدم المصطلحات القانونية الدقيقة.\n"
    "- لا تذكر أرقام مواد أو أرقام قوانين أو سنوات.\n"
    "- لا تكتب مقدمة أو شرحاً، اكتب نص الفقرة فقط."
)

_PARAPHRASE_SYSTEM = (
    "أنت خبير في القانون المصري ومتخصص في صياغة الاستعلامات القانونية."
)

_PARAPHRASE_PROMPT = (
    "السؤال الأصلي: {question}\n\n"
    "أعد صياغة هذا السؤال بـ {n} صيغ مختلفة، كل صيغة تستخدم مصطلحات قانونية "
    "بديلة قد ترد في نص القانون نفسه.\n"
    "- حافظ على المعنى الأصلي تماماً.\n"
    "- اكتب كل صيغة في سطر مستقل مسبوقة بـ - فقط.\n"
    "- لا تكتب أي شيء آخر."
)


@dataclass
class Expansion:
    """What a transformation produced for one query."""

    query: str
    kind: str
    #: Text(s) to retrieve with. For ``hyde`` a single hypothetical passage; for
    #: ``multiquery`` the original question plus its paraphrases.
    variants: list[str]

    @property
    def dense_texts(self) -> list[str]:
        return self.variants


def _key(kind: str, model: str, query: str, n: int) -> str:
    h = hashlib.blake2b(
        normalize_light(query).encode("utf-8"), digest_size=10
    ).hexdigest()
    return f"{kind}|{model}|{n}|{h}"


class ExpansionCache:
    """Disk-backed cache of LLM query expansions."""

    def __init__(self, path: Path | None = None):
        self.path = path or DEFAULT_CACHE
        self._data: dict[str, list[str]] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}
        self._dirty = False

    def get(self, kind: str, model: str, query: str, n: int) -> list[str] | None:
        return self._data.get(_key(kind, model, query, n))

    def put(self, kind: str, model: str, query: str, n: int,
            variants: list[str]) -> None:
        self._data[_key(kind, model, query, n)] = variants
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        self._dirty = False

    def __len__(self) -> int:
        return len(self._data)


#: Any CJK or Cyrillic character. Qwen2.5 code-switches out of Arabic under
#: instruction-heavy prompts — an observed paraphrase was
#: "请注意，您要求的第三种表述似乎被截断了", and another produced
#: "المادة الثالث十一" with Chinese numerals spliced into an Arabic phrase.
#: Retrieving on either is worse than not expanding at all.
_FOREIGN_SCRIPT = re.compile(r"[　-鿿Ѐ-ӿ＀-￯]")

#: Queries naming an explicit article number.
_NAMES_ARTICLE = re.compile(r"(?:الماده|ماده|مادة|المادة)\s*(?:رقم\s*)?\d+")


def names_article_number(query: str) -> bool:
    """Whether the query cites a specific article.

    These are excluded from HyDE deliberately. They already retrieve well
    (recall@1 0.705 against 0.567 for natural questions) precisely *because* they
    carry exact tokens, and the model does not know what any given article says —
    asked about article 31 it invented a passage about jurisdiction, and about
    article 71 a passage about sentencing. Replacing a precise, well-performing
    query with confident fabrication is a trade in the wrong direction, so the
    transform passes these through untouched.
    """
    return bool(_NAMES_ARTICLE.search(normalize_light(query)))


def enforce_article_consistency(original: str, variants: list[str]) -> list[str]:
    """Drop paraphrases that changed which article is being asked about.

    Observed on a question about **المادة رقم 31**, whose paraphrases included
    *الفصل الثالث عشر* (chapter 13) and *المادة الثلاثين* (article 30). Fusing
    retrieval over those searches for provisions the user never asked about —
    the same failure as HyDE on a lookup, arriving by a different route.

    For a query that names an article number the rule is strict: a paraphrase is
    kept only if it repeats **exactly the same digits**. Rewrites that spell the
    number in words are dropped rather than parsed, because Arabic ordinals are
    where the drift happened (*الثالثة* = 3 against *الثلاثين* = 30 differ by one
    letter) and an unverifiable rewrite has little upside — these queries already
    score 0.705 precisely on the exact token the original carries.

    Applied on the way *out* of the cache rather than before it, so the stored
    generations stay raw and a change here does not require regenerating.
    """
    if not names_article_number(original):
        return variants
    wanted = set(re.findall(r"\d+", original))
    out = [variants[0]] if variants else []
    for v in variants[1:]:
        if set(re.findall(r"\d+", v)) == wanted:
            out.append(v)
    return out


def _is_usable_arabic(text: str) -> bool:
    if _FOREIGN_SCRIPT.search(text):
        return False
    arabic = sum(1 for ch in text if "؀" <= ch <= "ۿ")
    return arabic >= 12 and arabic / max(1, len(text)) > 0.5


def _clean_passage(text: str) -> str:
    """Strip the framing an instruct model adds despite being told not to."""
    text = re.sub(r"^\s*(?:نص\s+)?(?:الفقرة|المادة|الإجابة)\s*[:：]\s*", "", text.strip())
    text = re.sub(r"^[\"'«]|[\"'»]$", "", text.strip())
    # Models sometimes leak an article number anyway; drop the citation prefix
    # rather than the sentence, since the prose after it is still useful.
    text = re.sub(r"^\s*\(?\s*مادة\s*\d+[^ء-ي]*", "", text)
    return " ".join(text.split())


def _parse_paraphrases(text: str, original: str) -> list[str]:
    """Parse the model's list, discarding anything unusable.

    Filters earn their place from observed failures:

    * non-Arabic lines — the model's meta-commentary and code-switching
    * lines much longer than the question — these are not reformulations but
      **assertions**. Asked to rephrase "what does article 71 say?", the model
      answered "article 71 governs conditional release", inventing the content.
      Retrieving on a fabricated claim searches for text that may not exist.
    """
    limit = max(120, int(len(original) * 1.8))
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^[-*•]\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line)
        line = line.replace("？", "؟").strip()
        if len(line) <= 8 or line.startswith("السؤال"):
            continue
        if not _is_usable_arabic(line) or len(line) > limit:
            continue
        out.append(line)
    return out


def hyde_passage(query: str, llm, cache: ExpansionCache | None = None) -> str:
    """One hypothetical statute-style passage answering ``query``.

    Falls back to the original question when generation fails or returns
    something unusably short — a degraded query beats a crashed pipeline, and
    the caller cannot tell the difference except in latency.
    """
    model = getattr(llm, "model", "unknown")
    if cache is not None:
        hit = cache.get("hyde", model, query, 1)
        if hit:
            return hit[0]

    if names_article_number(query):
        passage = query
    else:
        try:
            resp = llm.generate(
                _HYDE_PROMPT.format(question=query),
                system=_HYDE_SYSTEM,
                max_tokens=HYDE_MAX_TOKENS,
                temperature=0.0,
            )
            passage = _clean_passage(resp.text)
        except Exception:
            passage = ""

        if len(passage) < 40 or not _is_usable_arabic(passage):
            passage = query

    if cache is not None:
        cache.put("hyde", model, query, 1, [passage])
    return passage


def paraphrases(
    query: str,
    llm,
    cache: ExpansionCache | None = None,
    n: int = DEFAULT_N_PARAPHRASES,
) -> list[str]:
    """``[original] + up to n paraphrases``.

    The original is always first and always present: a paraphrase can drift, and
    losing the user's actual wording from the fused pool would trade a known
    query for several guesses.
    """
    model = getattr(llm, "model", "unknown")
    if cache is not None:
        hit = cache.get("multiquery", model, query, n)
        if hit:
            return enforce_article_consistency(query, hit)

    try:
        resp = llm.generate(
            _PARAPHRASE_PROMPT.format(question=query, n=n),
            system=_PARAPHRASE_SYSTEM,
            max_tokens=PARAPHRASE_MAX_TOKENS,
            temperature=0.0,
        )
        variants = _parse_paraphrases(resp.text, query)[:n]
    except Exception:
        variants = []

    out = [query] + [v for v in variants if normalize_light(v) != normalize_light(query)]
    if cache is not None:
        cache.put("multiquery", model, query, n, out)
    return enforce_article_consistency(query, out)


def expand(
    query: str,
    kind: str,
    llm=None,
    cache: ExpansionCache | None = None,
    n: int = DEFAULT_N_PARAPHRASES,
) -> Expansion:
    """Dispatch to a transformation, or pass the query through unchanged."""
    if kind == "none" or llm is None:
        return Expansion(query, "none", [query])
    if kind == "hyde":
        return Expansion(query, "hyde", [hyde_passage(query, llm, cache)])
    if kind == "multiquery":
        return Expansion(query, "multiquery", paraphrases(query, llm, cache, n))
    raise ValueError(f"unknown query transform: {kind!r}")
