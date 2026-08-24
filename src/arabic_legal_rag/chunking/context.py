"""Deterministic contextual enrichment of the text that gets embedded.

Anthropic's "contextual retrieval" prepends an LLM-written blurb situating each
chunk inside its document. Measured against this corpus that trade did not hold:
generating one blurb per article costs 17-26 GPU-hours on the local 7B/3B models,
and a spot check found the quantised models inverting legal meaning — one blurb
rendered "بناء على اذن مسبب من القاضى الجزئى" (with a reasoned warrant) as "دون
الحاجة إلى إذن قاضي جزائي" (without one). A wrong answer is visible and can be
retried; a wrong *context* is baked into the vectors and silently mis-ranks that
article forever.

The failure analysis also said the LLM version was aimed at the wrong target.
Of the 69 recall@1 misses, only 3 (4.3%) were "right document, wrong article" —
the case a situating blurb helps. The large buckets were a **different law
entirely** (42%) and a **court ruling winning over a statute** (19%), i.e. the
retriever losing genre and subject, not intra-document position.

Both of those are already labelled in the corpus and were simply never embedded:
``segment_kind`` distinguishes statute from ruling, and ``categories`` carries a
subject vocabulary. This module turns them into a short prefix. No model, no
hallucination, and it is derived from stored fields, so it is reproducible.
"""

from __future__ import annotations

import re

from ..arabic import normalize_aggressive

#: Genre marker. ``segment_kind`` is assigned by the chunker from structural
#: evidence, which makes it a far more reliable genre signal than the category
#: strings — 25,759 chunks are rulings and the corresponding collection category
#: is present on 25,754 of them, so the categories are close but not exact.
GENRE_STATUTE = "نص تشريعي"
GENRE_RULING = "حكم قضائي"

#: Categories naming the *collection a document was scraped from* rather than
#: its subject. Left in, these would attach "نقض مدني جزء اول" to 14,661 chunks
#: — a high-document-frequency term that carries no topical information and
#: dilutes the genuinely discriminative categories next to it.
_COLLECTION_CATEGORIES = frozenset(
    normalize_aggressive(s)
    for s in (
        "النقض و المحكمة الادارية",
        "نقض مدني",
        "نقض جنائي",
        "اداريا عليا",
        "القوانين والتشريعات",
        "الاكواد",
        "موسوعات",
        "حكم",
    )
)

#: Volume/part markers appended to collection names ("... جزء اول",
#: "... الجزء الاول"). Stripped before the stoplist comparison so that every
#: volume of one collection collapses onto the same entry.
_VOLUME_SUFFIX = re.compile(r"\s*(?:ال)?جزء\s+\S+\s*$")

#: Cap on subject labels in the prefix. Chunks carry up to three categories and
#: they are ordered broad-to-narrow, so the tail is the least informative; two
#: keeps the prefix from outweighing short articles, whose whole body can be
#: under 30 tokens.
MAX_SUBJECTS = 2


def genre_label(segment_kind: str) -> str:
    return GENRE_RULING if segment_kind == "ruling" else GENRE_STATUTE


def subject_labels(
    categories: list[str] | None,
    law_name: str = "",
    limit: int = MAX_SUBJECTS,
) -> list[str]:
    """Subject categories worth embedding, in corpus order.

    Drops collection names, and drops any category already implied by the law
    title — the constitution's chunks are categorised "الدستور" under a document
    named "الدستور", and repeating it repeats a term the citation header carries
    anyway.
    """
    law_key = normalize_aggressive(law_name.replace("_", " "))
    out: list[str] = []
    seen: set[str] = set()
    for raw in categories or []:
        label = _VOLUME_SUFFIX.sub("", (raw or "").strip())
        if not label:
            continue
        key = normalize_aggressive(label)
        if not key or key in seen or key in _COLLECTION_CATEGORIES:
            continue
        if law_key and (key in law_key or law_key in key):
            continue
        seen.add(key)
        out.append(label)
        if len(out) >= limit:
            break
    return out


def context_prefix(
    citation: str,
    segment_kind: str,
    categories: list[str] | None,
    law_name: str = "",
) -> str:
    """The bracketed prefix prepended to chunk text before embedding."""
    bits = [f"[{citation}]", f"[{genre_label(segment_kind)}]"]
    subjects = subject_labels(categories, law_name)
    if subjects:
        bits.append(f"[{'، '.join(subjects)}]")
    return " ".join(bits)
