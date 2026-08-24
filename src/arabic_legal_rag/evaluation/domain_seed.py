"""Ground truth for domains beyond criminal law — sourced from the corpus itself.

**Why this module exists.** No second Hugging Face dataset supplies verbatim
article text for Egyptian personal-status, civil, commercial or labor law (three
candidates were checked and rejected — wrong jurisdiction, unmatched edition, or
no usable text; see ``reports/dataset_search.md``). The 33-question curated eval
set is entirely criminal law as a result, because that is all
``fr3on/eg-legal-instruction-following`` actually contains.

**The constraint this module has to satisfy.** Ground truth must not come from
the same pipeline it will be used to evaluate. For criminal law, that was easy —
an independent dataset supplied the article text and we only had to *locate* it
in the corpus. Here there is no independent source, so the corpus has to supply
both the haystack and the answer. The risk is real: if gold spans were taken
from ``chunking/segment.py``'s production output (with its packing, splitting
and section-hierarchy logic), the article-boundary chunker would be scored
against its own decisions, and any bug in it would silently pass.

**The mitigation.** Gold spans are extracted by locating consecutive bare
``مادة N`` headings and slicing the raw text between them — no packing, no
splitting, no header repetition, none of the logic that actually produces the
indexed chunks. Only the underlying fact "legal articles are numbered ``مادة N``
in this corpus" is reused, which is a property of the text, not a modelling
choice. A production chunk and a gold span can therefore differ even when they
cover the same article, which is what keeps the comparison fair.

**Jurisdiction filtering.** The corpus is billed as Egyptian legal text but is
not uniformly so — ``doc_00068`` is literally titled "قانون العمل السعودي"
(Saudi labour law). Documents whose title names a non-Egyptian jurisdiction are
excluded; see ``NON_EGYPT_MARKERS``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from .. import config as C
from ..arabic import arabic_ratio, normalize_aggressive, normalize_light
from ..chunking.segment import find_article_candidates, validate_article_sequence

#: Excludes documents from the two laws already covered by the criminal-law
#: (fr3on-anchored) slice, so the two slices stay non-overlapping.
CRIMINAL_LAW_MARKERS = r"الإجراءات الجنائية|العقوبات"

#: Titles naming a jurisdiction other than Egypt. The corpus's own card and
#: `law_name` field make no jurisdiction guarantee; these were found by
#: sampling "labour law" candidates and discovering Saudi content mixed in.
NON_EGYPT_MARKERS = (
    "السعودي", "السعودية", "الاردن", "الأردن", "الكويت", "قطر", "الامارات",
    "الإمارات", "البحرين", "عمان", "لبنان", "سوريا", "العراق", "المغرب",
    "تونس", "الجزائر", "ليبيا", "السودان", "فلسطين", "اليمن",
)

#: (regex over law_name, domain label). Regexes deliberately loose — Egyptian
#: legal titles vary in exact wording (hamza forms, "لغير المسلمين" suffixes),
#: and some ``law_name`` values join words with underscores instead of spaces
#: (e.g. ``قوانين_الأحوال_الشخصية``), so matching is done against a
#: space-normalised copy of the title (see ``classify_domain``).
DOMAIN_PATTERNS: list[tuple[str, str]] = [
    (r"أحوال شخصية|الأحوال الشخصية", "personal_status"),
    (r"(?<!ال)مدني|القانون المدني", "civil"),
    (r"مرافعات", "civil_procedure"),
    (r"اثبات|إثبات", "evidence"),
    (r"تجار", "commercial"),
    (r"ايجار|إيجار", "rent"),
    (r"عمل(?!.*السعود)", "labor"),
    (r"اداري|إداري", "administrative"),
    (r"ملكية|الملكية", "property"),
    (r"ميراث|وصية|وراثة", "inheritance"),
]

MIN_ARTICLE_CHARS = 150
MAX_ARTICLE_CHARS = 3000
#: Documents need at least this many validated headings to be treated as a
#: genuine statute rather than a topical ruling-compilation document.
MIN_HEADINGS_PER_DOC = 3


@dataclass
class DomainSeed:
    """A gold article sourced directly from the corpus, independent of segment.py's
    production chunking logic."""

    seed_id: str
    domain: str
    doc_id: str
    law_title: str
    article_no: str
    article_text: str
    char_start: int
    char_end: int

    def to_dict(self) -> dict:
        return asdict(self)


def is_egyptian(law_name: str) -> bool:
    # NFKC-normalised for the same reason as classify_domain: a decomposed
    # hamza would silently defeat a plain substring check.
    normalized = normalize_light(law_name)
    return not any(marker in normalized for marker in NON_EGYPT_MARKERS)


def classify_domain(law_name: str) -> str | None:
    """Match a law title against ``DOMAIN_PATTERNS``.

    Found by a debugging session, not by inspection: ``doc_00000``'s
    ``law_name`` renders identically to ``قوانين_الأحوال_الشخصية`` when printed,
    but is stored with a **decomposed** hamza (bare alef U+0627 followed by
    combining-hamza-above U+0654) instead of the precomposed ``أ`` (U+0623).
    Visually indistinguishable, byte-different, so a raw regex silently missed
    it and the whole ``personal_status`` domain scored zero matches. Routing
    through ``normalize_light`` (NFKC) composes both forms to the same
    codepoint before matching — the fix is one call, but the corpus should not
    be trusted to use one consistent Unicode form anywhere else either.
    """
    normalized = normalize_light(law_name.replace("_", " "))
    for pattern, label in DOMAIN_PATTERNS:
        if re.search(pattern, normalized):
            return label
    return None


def extract_raw_spans(text: str) -> list[tuple[str, str, int, int]]:
    """Locate validated article headings and slice raw text between them.

    Returns ``[(article_no, text, char_start, char_end), ...]``. Deliberately
    bypasses ``segment.py``'s ``segment_document`` (which packs short articles,
    splits long ones, and repeats headers on continuation parts) — this takes
    only the validated heading *positions* and does a plain slice, so the
    resulting span is not shaped by any decision the production chunker makes.
    """
    candidates = validate_article_sequence(find_article_candidates(text))
    if len(candidates) < MIN_HEADINGS_PER_DOC:
        return []

    spans = []
    for i, marker in enumerate(candidates):
        end = candidates[i + 1].start if i + 1 < len(candidates) else len(text)
        span_text = text[marker.start:end].strip()
        if MIN_ARTICLE_CHARS <= len(span_text) <= MAX_ARTICLE_CHARS:
            label = f"{marker.number}" + (f" {marker.suffix}" if marker.suffix else "")
            spans.append((label, span_text, marker.start, end))
    return spans


def build_domain_seeds(corpus: pd.DataFrame | None = None) -> list[DomainSeed]:
    """Scan the corpus for non-criminal-law, Egyptian, article-structured documents."""
    from ..ingest import load_corpus

    df = corpus if corpus is not None else load_corpus()
    is_criminal = df.law_name.str.contains(CRIMINAL_LAW_MARKERS, na=False, regex=True)
    df = df[~is_criminal]

    # The corpus has 349 exactly-duplicated documents (see data_profile.md).
    # Two questions drawn from the same underlying text are not two independent
    # data points — they would inflate n and understate the true sampling
    # error, exactly the mistake that made the round-1 significance numbers
    # untrustworthy in the first place. Keep the first copy of each text.
    seen_text: set[str] = set()
    keep_ids: set[str] = set()
    for row in df.itertuples():
        key = normalize_aggressive(row.text)[:500]
        if key in seen_text:
            continue
        seen_text.add(key)
        keep_ids.add(row.doc_id)
    df = df[df.doc_id.isin(keep_ids)]

    seeds: list[DomainSeed] = []
    for row in df.itertuples():
        law_name = row.law_name or ""
        if not is_egyptian(law_name):
            continue
        domain = classify_domain(law_name)
        if domain is None:
            continue
        if arabic_ratio(row.text[:3000]) < 0.9:
            continue

        for article_no, text, start, end in extract_raw_spans(row.text):
            seeds.append(
                DomainSeed(
                    seed_id=f"dom_{len(seeds):04d}",
                    domain=domain,
                    doc_id=row.doc_id,
                    law_title=law_name,
                    article_no=article_no,
                    article_text=text,
                    char_start=start,
                    char_end=end,
                )
            )
    return seeds


def write_domain_seeds(seeds: list[DomainSeed], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in seeds:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")


def read_domain_seeds(path: Path) -> list[DomainSeed]:
    with path.open("r", encoding="utf-8") as fh:
        return [DomainSeed(**json.loads(line)) for line in fh if line.strip()]
