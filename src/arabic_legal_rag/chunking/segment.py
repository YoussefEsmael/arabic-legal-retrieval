"""Recovering legal structure from unstructured Arabic text.

This module is where the project's central chunking decision lives, so the
reasoning is written out rather than implied.

**The situation.** Every document in the corpus is a single unbroken run of
~15,000 characters with no newlines, no headings, no markup. A document is an
entire law (median 2.4k tokens, max 235k), not an article. So the retrievable
unit has to be *manufactured*, and the only raw material is inline Arabic
markers.

**The trap.** The obvious move — "split on مادة" — is wrong, because ``مادة``
does double duty in legal Arabic:

    heading:    ``... ضمائرهم وأحكام القانون . [ مادة 2 ] يعد محاميا من يقيد ...``
    reference:  ``... وجوب أن يتنازل كل من الطرفين ... فى معنى المادة 549 من القانون المدنى``

Splitting on the second form cuts a court ruling in half at the moment it cites
a statute — destroying exactly the passage a user's question is about. Measured
on this corpus: 8,409 definite (``المادة``) vs 11,201 bare (``مادة``)
occurrences in the first 800 documents, so this is not a rare edge case.

**The discriminator.** Two independent signals, combined:

1. *Lexical* — headings are bare (``مادة``), sit after a sentence boundary or
   bracket, and are followed by the article body or a delimiter. References are
   definite (``المادة``), follow prepositions (``فى``, ``نص``, ``لأحكام``), and
   are followed by ``من`` naming another law. In the sample, ``من`` follows
   ``المادة N`` 3,298 times and is the single most common continuation.
2. *Sequential* — real headings are numbered consecutively. Measured over the
   first 800 documents, bare-``مادة`` number sequences increase monotonically
   **98%** of the time; ``المادة`` sequences only **50%**, i.e. indistinguishable
   from citations appearing in arbitrary order. Stage 2 exploits this by keeping
   only candidates that form an increasing run.

Sequence validation must tolerate *resets*, because several documents
concatenate multiple laws and article numbering restarts at 1 — a reset is
accepted only when the following candidate continues from it, which
distinguishes "new law starts here" from "stray citation to article 3".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..arabic import normalize_digits, ordinal_word_to_int

# --------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------

_AR = "ا-ي"

#: مادة / ماده, optionally definite, optionally bracketed, then a number.
#: Captures: definite article, opening bracket, the number, the مكرر suffix.
RX_ARTICLE = re.compile(
    rf"(?<![{_AR}])"
    r"(?P<def>ال)?"
    r"ماد[ةه]\s*"
    r"(?P<open>[\(\[])?\s*"
    r"(?P<num>[0-9٠-٩]{1,4})"
    r"\s*(?P<close>[\)\]])?"
    r"(?P<mukarrar>\s*مكرر[اًةه]?(?:\s*(?:ثانيا|ثالثا|رابعا|خامسا))?)?"
)

#: مادة followed by an Arabic ordinal word instead of a digit ("المادة الأولى").
RX_ARTICLE_ORDINAL = re.compile(
    rf"(?<![{_AR}])(?P<def>ال)?ماد[ةه]\s+(?P<word>ال[{_AR}]{{3,10}})"
)

#: Court of Cassation appeal citation.
RX_RULING = re.compile(
    rf"(?<![{_AR}])الطعن\s+رقم\s*(?P<num>[0-9٠-٩]{{1,6}})\s*لسنة\s*(?P<year>[0-9٠-٩]{{1,4}})"
)

#: An enacting formula naming a specific statute — "قانون رقم 77 لسنة 1943",
#: "مرسوم بقانون رقم 25 لسنة 1929", "قرار بقانون رقم 5 لسنة 1996".
#: Used to *name* sub-laws inside compilation documents; never to locate them
#: (see ``find_sub_law_spans`` for why that distinction matters).
RX_ENACTING = re.compile(
    rf"(?<![{_AR}])(?:مرسوم\s+ب|قرار\s+ب|ال)?قانون\s+رقم\s*"
    r"(?P<num>[0-9٠-٩]{1,4})\s*لسنة\s*(?P<year>[0-9٠-٩]{4})"
)

#: Hierarchy headers, ordered outermost -> innermost.
HIERARCHY_LEVELS: dict[str, int] = {"الكتاب": 0, "الباب": 1, "الفصل": 2, "الفرع": 3}
RX_HIERARCHY = re.compile(
    rf"(?<![{_AR}])(?P<kind>الكتاب|الباب|الفصل|الفرع)\s+(?P<name>(?:ال[{_AR}]{{3,12}})"
    rf"(?:\s+(?:عشر|عشرة))?)"
)

#: Characters that legitimately precede a heading (sentence end / bracketing).
_BOUNDARY_BEFORE = set(".:؛،-–—()[]|0123456789 ")

#: Tokens that, when they precede مادة, mark it as a cross-reference.
_REFERENCE_CUES = frozenset(
    """
    في فى من نص نصت لنص بنص حكم لحكم احكام لاحكام باحكام وفقا طبقا عملا
    بمقتضي بمقتضى مفاد مؤدي مؤدى معني معنى تطبيق بتطبيق عليها اليها المقررة
    """.split()
)

#: Tokens that, when they follow مادة N, mark it as a cross-reference.
_REFERENCE_FOLLOWERS = frozenset(["من", "منه", "منها", "مكررا"])


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------


@dataclass
class Marker:
    start: int
    end: int
    kind: str  # "article" | "ruling" | "hierarchy"
    label: str
    number: int | None = None
    suffix: str = ""
    hierarchy_kind: str | None = None
    #: Lexical evidence that this is a heading, in [0, 1].
    prior: float = 0.0


def _prev_word(text: str, pos: int) -> str:
    before = text[max(0, pos - 40) : pos].strip()
    return before.split()[-1] if before.split() else ""


def _next_word(text: str, pos: int) -> str:
    after = text[pos : pos + 40].strip()
    return after.split()[0] if after.split() else ""


def _heading_prior(text: str, m: re.Match) -> float:
    """Lexical probability that this ``مادة`` occurrence is a heading.

    Deliberately a transparent additive score rather than a learned model: with
    ~40 eval questions there is nothing to train on, and a reviewer can check
    each term against the corpus statistics quoted in the module docstring.
    """
    score = 0.5

    # Definite form is the reference form.
    score += -0.30 if m.group("def") else 0.20

    # Bracketed "[ مادة 5 ]" is unambiguously a heading in this corpus.
    if m.group("open") and m.group("close"):
        score += 0.30

    prev = _prev_word(text, m.start()).strip("().,؛،")
    if prev in _REFERENCE_CUES:
        score -= 0.40
    prev_char = text[m.start() - 1] if m.start() > 0 else "."
    if prev_char in _BOUNDARY_BEFORE or m.start() == 0:
        score += 0.15

    nxt = _next_word(text, m.end())
    if nxt in _REFERENCE_FOLLOWERS:
        score -= 0.35
    # A delimiter or a verb right after the number is heading-shaped.
    if nxt[:1] in {"-", "–", ":", "]", ")", "—"}:
        score += 0.20

    return max(0.0, min(1.0, score))


def find_article_candidates(text: str) -> list[Marker]:
    out: list[Marker] = []
    for m in RX_ARTICLE.finditer(text):
        num_s = normalize_digits(m.group("num"))
        if not num_s.isdigit():
            continue
        suffix = (m.group("mukarrar") or "").strip()
        label = f"مادة {num_s}" + (f" {suffix}" if suffix else "")
        out.append(
            Marker(
                start=m.start(),
                end=m.end(),
                kind="article",
                label=label,
                number=int(num_s),
                suffix=suffix,
                prior=_heading_prior(text, m),
            )
        )

    for m in RX_ARTICLE_ORDINAL.finditer(text):
        n = ordinal_word_to_int(m.group("word"))
        if n is None:
            continue
        # Reuse the same lexical prior machinery via a light shim.
        prev = _prev_word(text, m.start()).strip("().,؛،")
        prior = 0.5 + (-0.30 if m.group("def") else 0.20) + (-0.40 if prev in _REFERENCE_CUES else 0.0)
        out.append(
            Marker(
                start=m.start(),
                end=m.end(),
                kind="article",
                label=f"مادة {m.group('word')}",
                number=n,
                prior=max(0.0, min(1.0, prior)),
            )
        )

    out.sort(key=lambda k: k.start)
    return out


def find_ruling_candidates(text: str) -> list[Marker]:
    out: list[Marker] = []
    for m in RX_RULING.finditer(text):
        num = normalize_digits(m.group("num")).lstrip("0") or "0"
        year = normalize_digits(m.group("year"))
        out.append(
            Marker(
                start=m.start(),
                end=m.end(),
                kind="ruling",
                label=f"الطعن رقم {num} لسنة {year}",
                prior=1.0,
            )
        )
    return out


def find_hierarchy_markers(text: str) -> list[Marker]:
    out: list[Marker] = []
    for m in RX_HIERARCHY.finditer(text):
        kind = m.group("kind")
        name = m.group("name").strip()
        if ordinal_word_to_int(name) is None and name not in _ORDINAL_EXTRA:
            continue  # "الباب المفتوح" is prose, not a header
        out.append(
            Marker(
                start=m.start(),
                end=m.end(),
                kind="hierarchy",
                label=f"{kind} {name}",
                hierarchy_kind=kind,
                prior=1.0,
            )
        )
    return out


#: Ordinals beyond the first ten, written out, that appear as section names.
_ORDINAL_EXTRA = frozenset(
    """
    الحادي الحاديه الحادية الثاني عشر الثالث الرابع الخامس السادس السابع الثامن
    التاسع العاشر التمهيدي التمهيدى الاول الاولي الاولى
    """.split()
)


# --------------------------------------------------------------------------
# Stage 2: sequence validation
# --------------------------------------------------------------------------


def validate_article_sequence(
    candidates: list[Marker],
    *,
    prior_floor: float = 0.45,
    max_forward_gap: int = 25,
    reset_continuation_gap: int = 3,
) -> list[Marker]:
    """Keep candidates that form an increasing article-number run.

    Greedy left-to-right with one-step lookahead rather than a global longest
    increasing subsequence, for two reasons: laws restart numbering when a
    document concatenates several statutes (a global LIS would silently drop
    every article of the second law), and a greedy pass with an explicit reset
    rule is auditable — you can point at the accept/reject reason for any given
    marker.
    """
    accepted: list[Marker] = []
    last: int | None = None

    for i, cand in enumerate(candidates):
        if cand.prior < prior_floor:
            continue
        n = cand.number
        if n is None:
            continue

        if last is None:
            accepted.append(cand)
            last = n
            continue

        if n > last and (n - last) <= max_forward_gap:
            accepted.append(cand)
            last = n
            continue

        if n == last and cand.suffix:
            # "مادة 5" followed by "مادة 5 مكرر" — a genuine amended article.
            accepted.append(cand)
            continue

        # Possible numbering reset (a second law begins in the same document).
        # Accept only if the next viable candidate *continues tightly* from
        # here — "مادة 1" followed by "مادة 2" is a restart, whereas "مادة 3"
        # followed by "مادة 13" is a citation dropped into the middle of an
        # ongoing sequence. Merely requiring the next number to be larger is
        # not enough, since after "مادة 12" every later article qualifies.
        if n <= last:
            nxt = next(
                (
                    c
                    for c in candidates[i + 1 : i + 4]
                    if c.number is not None and c.prior >= prior_floor
                ),
                None,
            )
            if nxt is not None and n < nxt.number <= n + reset_continuation_gap:
                accepted.append(cand)
                last = n
            continue

        # Forward jump too large to be consecutive numbering.
        if cand.prior >= 0.75:
            accepted.append(cand)
            last = n

    return accepted


# --------------------------------------------------------------------------
# Sub-laws inside compilation documents
# --------------------------------------------------------------------------


@dataclass
class SubLaw:
    """One statute inside a document that bundles several."""

    start: int
    end: int
    #: "قانون رقم 77 لسنة 1943", or None when no enacting formula was found.
    label: str | None

    def contains(self, pos: int) -> bool:
        return self.start <= pos < self.end


#: How far back from a numbering restart to look for the enacting formula that
#: names the new statute. Generous because the formula is usually followed by a
#: subject clause and sometimes a chapter heading before article 1 appears.
_ENACTING_LOOKBACK = 700


def find_sub_law_spans(text: str, articles: list[Marker]) -> list[SubLaw]:
    """Split a document into separately-numbered statutes.

    **Why restarts drive this, not header text.** A document like
    ``قوانين_الأحوال_الشخصية`` bundles ~19 statutes — the 1920 maintenance law,
    the 1929 divorce law, the 1943 inheritance law — each numbering its articles
    from 1. Searching for "قانون رقم N لسنة Y" to find them fails badly, because
    that formula appears constantly as a *cross-reference* inside article bodies
    ("المعدل بالقانون رقم 100 لسنة 1985"), exactly the heading-vs-citation
    problem that ``validate_article_sequence`` already solves for articles.

    So the *boundaries* come from a signal that is already validated: a
    numbering restart (article N followed by article M <= N) means a new statute
    began. The enacting formula is then used only to *name* the span that was
    already located — looked up backwards from the restart. If no formula is
    found, the span still exists with ``label=None``; an unnamed sub-law is
    still a distinct sub-law, and conflating it with its neighbour would
    reintroduce the ambiguity this function exists to remove.
    """
    numbered = [a for a in articles if a.number is not None]
    if len(numbered) < 2:
        return []

    # Boundary = index into `numbered` where numbering restarts.
    restarts: list[int] = []
    for i in range(1, len(numbered)):
        prev, cur = numbered[i - 1], numbered[i]
        # A "5 مكرر" following "5" is an amendment, not a new statute.
        if cur.number <= prev.number and not cur.suffix:
            restarts.append(i)

    if not restarts:
        return []

    starts = [0] + [numbered[i].start for i in restarts]
    ends = starts[1:] + [len(text)]
    # Index into `numbered` of each span's first article, used to bound the
    # search window for the enacting formula.
    first_article_idx = [0] + restarts

    raw: list[tuple[int, int, str | None]] = []
    for start, end, art_idx in zip(starts, ends, first_article_idx):
        # The enacting formula sits between the previous statute's last article
        # and this statute's first one. For every span after the first, that
        # region ends at `start`; for the *first* span `start` is 0 and the
        # formula lies just inside it, before article 1 — so the window is
        # bounded by the first article's position rather than by `start`.
        window_end = numbered[art_idx].start
        window = text[max(0, start - _ENACTING_LOOKBACK) : window_end]
        matches = list(RX_ENACTING.finditer(window))
        label: str | None = None
        if matches:
            m = matches[-1]  # nearest formula preceding the first article
            num = normalize_digits(m.group("num"))
            year = normalize_digits(m.group("year"))
            label = f"قانون رقم {num} لسنة {year}"
        raw.append((start, end, label))

    return _uniquify(raw)


def _uniquify(raw: list[tuple[int, int, str | None]]) -> list[SubLaw]:
    """Guarantee every sub-law label is unique within its document.

    Two ways the naive label collides, both real in this corpus:

    * **The same statute appears twice.** Egyptian laws are commonly enacted as
      a short instrument carrying a few articles ("مواد الإصدار") plus an
      *annexed* law whose articles restart at 1. Both sit under
      "قانون رقم 77 لسنة 1943", so the label alone still cannot separate their
      two article-1s. Repeats get a part suffix.
    * **No enacting formula was found.** Several spans are genuinely unlabelled;
      leaving them all as ``None`` would merge distinct statutes back together,
      which is the exact ambiguity this is meant to remove. They get a stable
      positional label instead.
    """
    counts: dict[str, int] = {}
    for _, _, label in raw:
        if label:
            counts[label] = counts.get(label, 0) + 1

    seen: dict[str, int] = {}
    spans: list[SubLaw] = []
    for index, (start, end, label) in enumerate(raw, start=1):
        if not label:
            final = f"قسم {index}"
        elif counts[label] > 1:
            seen[label] = seen.get(label, 0) + 1
            final = f"{label} (ج{seen[label]})"
        else:
            final = label
        spans.append(SubLaw(start=start, end=end, label=final))
    return spans


def sub_law_at(spans: list[SubLaw], pos: int) -> str | None:
    for span in spans:
        if span.contains(pos):
            return span.label
    return None


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------


@dataclass
class Segment:
    start: int
    end: int
    kind: str  # "article" | "ruling" | "preamble"
    label: str | None = None
    article_no: str | None = None
    ruling_ref: str | None = None
    section_path: list[str] = field(default_factory=list)

    @property
    def length(self) -> int:
        return self.end - self.start


def _section_path_at(hierarchy: list[Marker], pos: int) -> list[str]:
    """Enclosing كتاب/باب/فصل/فرع headers in force at character ``pos``."""
    stack: dict[int, str] = {}
    for h in hierarchy:
        if h.start > pos:
            break
        level = HIERARCHY_LEVELS[h.hierarchy_kind]
        stack[level] = h.label
        for deeper in list(stack):
            if deeper > level:
                del stack[deeper]
    return [stack[k] for k in sorted(stack)]


def _resolve_ruling_boundary(text: str, marker: Marker) -> int:
    """Where the boundary for a ruling citation actually falls.

    Citations appear in two layouts. As a *leading* header
    (``الصلح الطعن رقم 16 لسنة 43 الموضوع : ...``) the boundary is before the
    citation. As a *trailing* attribution in parentheses
    (``... لا يعد الاتفاق صلحاً (الطعن رقم 1764 لسنة 51 ق - جلسة ... ص 902)``)
    the citation closes the passage it belongs to, so the boundary must fall
    *after* the closing bracket — otherwise every ruling gets separated from its
    own source reference.
    """
    window = text[max(0, marker.start - 3) : marker.start]
    if "(" not in window and "[" not in window:
        return marker.start
    close = text.find(")", marker.end)
    alt = text.find("]", marker.end)
    if close == -1 or (alt != -1 and alt < close):
        close = alt
    if close == -1 or close - marker.end > 200:
        return marker.end
    return close + 1


def segment_document(text: str, *, min_segment_chars: int = 40) -> list[Segment]:
    """Split one document into structural segments.

    Returns segments covering the whole document with no gaps, so no text is
    silently dropped — a property the test suite asserts.
    """
    if not text.strip():
        return []

    hierarchy = find_hierarchy_markers(text)
    articles = validate_article_sequence(find_article_candidates(text))
    rulings = find_ruling_candidates(text)

    cuts: list[tuple[int, Marker]] = []
    for a in articles:
        cuts.append((a.start, a))
    for r in rulings:
        cuts.append((_resolve_ruling_boundary(text, r), r))
    cuts.sort(key=lambda t: t[0])

    # Drop cuts that land too close together to be meaningful units.
    deduped: list[tuple[int, Marker]] = []
    for pos, marker in cuts:
        if deduped and pos - deduped[-1][0] < min_segment_chars:
            continue
        deduped.append((pos, marker))

    segments: list[Segment] = []
    if not deduped:
        return [
            Segment(0, len(text), "preamble", section_path=_section_path_at(hierarchy, 0))
        ]

    # Text before the first cut is the preamble (law title, enacting formula).
    # It is emitted whatever its length: ``min_segment_chars`` exists to stop
    # closely-spaced *article* cuts from making meaningless slivers, and applying
    # it here instead discarded the law's own title — often the only place the
    # document names itself, and the text most needed to identify it.
    first_cut = deduped[0][0]
    if first_cut > 0:
        segments.append(
            Segment(0, first_cut, "preamble", section_path=_section_path_at(hierarchy, 0))
        )

    for i, (pos, marker) in enumerate(deduped):
        end = deduped[i + 1][0] if i + 1 < len(deduped) else len(text)
        if marker.kind == "article":
            seg = Segment(
                pos,
                end,
                "article",
                label=marker.label,
                article_no=f"{marker.number}{' ' + marker.suffix if marker.suffix else ''}",
                section_path=_section_path_at(hierarchy, pos),
            )
        else:
            seg = Segment(
                pos,
                end,
                "ruling",
                label=marker.label,
                ruling_ref=marker.label,
                section_path=_section_path_at(hierarchy, pos),
            )
        segments.append(seg)

    return segments
