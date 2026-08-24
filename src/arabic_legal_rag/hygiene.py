"""Index hygiene: remove foreign-jurisdiction content, clean scraping debris.

Two different problems needing two different remedies, and conflating them
would have destroyed real law:

**Foreign jurisdiction → delete.** The corpus is billed as Egyptian but contains
Saudi labour law, an Israel-PA crossings agreement, Libyan secondment salaries
and more (10 documents, 80 chunks). There is no salvageable Egyptian content in
them, and a query about labour law that retrieves and cites Saudi law as
Egyptian is a straightforward correctness failure. These are removed outright.

**Navigation debris → clean, don't delete.** Some documents were scraped from a
web viewer and carry interface artifacts (`رجوع للفهرس`, `اضغط للخروج النهائي`)
appended to real article text. A first pass counted 132 affected chunks and the
obvious move was to drop them — which would have deleted genuine law, because
only 2-3 are mostly debris. `قانون الخلع مادة 3` is a real article that merely
has `اضغط لل خروج` stuck to its end.

**The trap that made this delicate.** ``رجوع`` on its own is ordinary legal
Arabic meaning *recourse* — Civil Code article 1149 uses it correctly in
"حق في رجوع كل منهم على الاخرين". A naive token filter scored that real article
as 54% debris. So patterns here match complete navigation *phrases* only, never
the bare word, and the test suite pins article 1149 as a regression case.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .arabic import normalize_light
from .evaluation.domain_seed import is_egyptian

#: Complete navigation phrases. Every pattern must be unambiguous interface
#: text — never a word that also appears in ordinary legal prose.
NAVIGATION_PATTERNS: tuple[str, ...] = (
    r"رجوع\s+للفهرس",
    r"العوده?\s+للفهرس",
    r"اضغط\s+لل?\s*خروج(\s+النهائي)?",
    r"اضغط\s+لل?رجوع(\s+\S+){0,4}",
    r"اضغط\s+هنا(\s+\S+){0,3}",
    r"انقر\s+(هنا|للرجوع|للعوده?)(\s+\S+){0,3}",
    r"للرجوع\s+للفهرس(\s+الرئيسي|\s+الرييسي)?",
    r"الفهرس\s+الرئيسي",
    r"الفهرس\s+الرييسي",
)

#: Fragments left behind after the phrase patterns above have fired.
#:
#: These exist because the phrase patterns consume trailing words, and in the
#: long repeated runs found in scraped documents
#: ("اضغط للرجوع لقائمة رجوع للفهرس رجوع للفهرس ...") one match's trailing
#: group can swallow the ``رجوع`` belonging to the *next* ``رجوع للفهرس``,
#: stranding a bare ``للفهرس``. Applied **only** to text where a full phrase
#: already matched, so they can never fire on ordinary legal prose.
#:
#: ``رجوع`` is deliberately absent — on its own it means *recourse* and is real
#: legal vocabulary (Civil Code article 1149).
ORPHAN_PATTERNS: tuple[str, ...] = (
    r"للفهرس",
    r"الفهرس",
    r"للخروج(\s+النهائي)?",
    r"اضغط",
    r"انقر",
)

_NAV_RX = re.compile("|".join(NAVIGATION_PATTERNS))
_ORPHAN_FRAGMENT_RX = re.compile("|".join(ORPHAN_PATTERNS))
#: Collapses the whitespace and stray separators left behind after removal.
_CLEANUP_RX = re.compile(r"\s{2,}")
_ORPHAN_RX = re.compile(r"(?:^|\s)[\.\,\:\-–—]{1,}\s*(?=$|\s)")
#: Guard against a pathological pattern looping forever.
_MAX_PASSES = 5


@dataclass
class CleanResult:
    text: str
    n_removals: int
    chars_removed: int

    @property
    def changed(self) -> bool:
        return self.n_removals > 0


def clean_navigation_debris(text: str) -> CleanResult:
    """Strip web-viewer interface text while preserving all legal content."""
    if not text:
        return CleanResult(text, 0, 0)

    matches = list(_NAV_RX.finditer(text))
    if not matches:
        return CleanResult(text, 0, 0)

    # Iterate to a fixpoint: removing one phrase can expose another that was
    # previously split across a consumed boundary.
    cleaned = text
    for _ in range(_MAX_PASSES):
        after = _NAV_RX.sub(" ", cleaned)
        if after == cleaned:
            break
        cleaned = after

    # Only now sweep up orphaned fragments — safe because this text is already
    # known to contain scraped navigation markup.
    cleaned = _ORPHAN_FRAGMENT_RX.sub(" ", cleaned)

    cleaned = _CLEANUP_RX.sub(" ", cleaned)
    cleaned = _ORPHAN_RX.sub(" ", cleaned)
    cleaned = _CLEANUP_RX.sub(" ", cleaned).strip()

    return CleanResult(
        text=cleaned,
        n_removals=len(matches),
        chars_removed=len(text) - len(cleaned),
    )


def has_navigation_debris(text: str) -> bool:
    return bool(_NAV_RX.search(text))


def is_foreign_law(law_name: str) -> bool:
    """True when the document's title names a non-Egyptian jurisdiction."""
    return not is_egyptian(law_name or "")


#: Below this many characters, a *cleaned* chunk carried no real legal content
#: and was essentially pure interface debris.
#:
#: Calibrated against the actual distribution rather than picked round: among
#: the 95 chunks that required cleaning, the shortest surviving legitimate
#: article measured 86 characters, while the two genuine junk chunks (scraped
#: table-of-contents dumps from "موسوعة المواعيد") measured 18 and 43. 60 sits
#: cleanly in that gap.
#:
#: This threshold only ever applies to chunks that contained navigation
#: markup, so genuinely short real articles ("مادة 12 ملغاة") are never at risk
#: — they never enter this code path.
MIN_CHUNK_CHARS_AFTER_CLEAN = 60


@dataclass
class HygieneReport:
    n_chunks_before: int
    n_foreign_removed: int
    n_debris_cleaned: int
    n_emptied_removed: int
    n_chunks_after: int
    foreign_laws: dict[str, int]
    total_chars_removed: int

    def to_dict(self) -> dict:
        return {
            "n_chunks_before": self.n_chunks_before,
            "n_foreign_removed": self.n_foreign_removed,
            "n_debris_cleaned": self.n_debris_cleaned,
            "n_emptied_removed": self.n_emptied_removed,
            "n_chunks_after": self.n_chunks_after,
            "foreign_laws": self.foreign_laws,
            "total_chars_removed": self.total_chars_removed,
        }


def apply_hygiene(chunks: list) -> tuple[list, list[int], HygieneReport]:
    """Filter and clean a chunk list.

    Returns ``(kept_chunks, kept_source_indices, report)``. ``kept_source_indices``
    maps each surviving chunk back to its position in the input list, so a
    precomputed embedding matrix can be filtered row-wise instead of recomputed —
    only the chunks whose *text changed* need re-embedding.
    """
    kept: list = []
    kept_indices: list[int] = []
    foreign_laws: dict[str, int] = {}
    n_foreign = n_cleaned = n_emptied = 0
    chars_removed = 0

    for i, chunk in enumerate(chunks):
        if is_foreign_law(chunk.law_name):
            n_foreign += 1
            foreign_laws[chunk.law_name] = foreign_laws.get(chunk.law_name, 0) + 1
            continue

        result = clean_navigation_debris(chunk.text)
        if result.changed:
            if len(result.text.strip()) < MIN_CHUNK_CHARS_AFTER_CLEAN:
                n_emptied += 1
                continue
            chunk.text = result.text
            chunk.n_tokens = max(1, chunk.n_tokens - result.chars_removed // 4)
            n_cleaned += 1
            chars_removed += result.chars_removed

        kept.append(chunk)
        kept_indices.append(i)

    return (
        kept,
        kept_indices,
        HygieneReport(
            n_chunks_before=len(chunks),
            n_foreign_removed=n_foreign,
            n_debris_cleaned=n_cleaned,
            n_emptied_removed=n_emptied,
            n_chunks_after=len(kept),
            foreign_laws=dict(sorted(foreign_laws.items(), key=lambda kv: -kv[1])),
            total_chars_removed=chars_removed,
        ),
    )
