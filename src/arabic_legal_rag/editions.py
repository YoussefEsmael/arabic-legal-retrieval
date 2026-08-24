"""Edition awareness: the same statute recurring as successive amended texts.

Egyptian laws appear in this corpus several times over, and the copies are not
redundant — they are the law *as amended* at different points. ``قانون المرافعات``
exists as doc_00001 with no version markers and as doc_00177/doc_02371 titled
"طبقا لأحدث التعديلات … المعدل بالقانون رقم 76 لسنة 2007"; up to 29% of shared
articles differ, article 500 gaining 245 words. Collapsing those would destroy
the only evidence of which text is in force, and citing a superseded article is
a worse failure in legal QA than returning nothing.

So editions are kept, identified, and ranked — never merged. Two questions get
answered separately, because they fail independently:

  * **did retrieval find the right rule?** — any edition of the article counts
  * **did it cite the text in force?** — only the current edition counts

Recency comes from preamble markers, which are deterministic and auditable. When
a family carries no such evidence its members are left explicitly *co-equal*
rather than ordered by a guess: the Civil Code's three copies differ on ~1% of
articles with no version marker on any of them, and inventing an order there
would manufacture a "superseded" label the corpus does not support.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .arabic import normalize_aggressive

#: "طبقا لأحدث التعديلات" / "وفقاً لاحدث التعديلات" — the publisher's own claim
#: that this is the consolidated current text. Survives aggressive normalisation,
#: which folds أ→ا and strips tanween.
_CLAIMS_LATEST = re.compile(r"(?:طبقا|وفقا)\s*ل?لاحدث\s+التعديلات")

#: "المعدل بالقانون رقم 76 لسنة 2007" — the strongest available evidence, since
#: it names the amending instrument.
#:
#: ``لسن[ةه]`` rather than ``لسنة``: these patterns run on aggressively
#: normalised text, which folds ة to ه. Spelling them with the raw form silently
#: matched nothing and left every family unranked.
_AMENDED_BY = re.compile(r"المعدل\s+بالقانون\s+رقم\s+(\d{1,4})\s+لسن[ةه]\s+(\d{4})")

#: "قانون رقم 131 لسنة 1948" — the enacting law.
_ISSUED_BY = re.compile(r"قانون\s+رقم\s+(\d{1,4})\s+لسن[ةه]\s+(\d{4})")

#: Characters of a document's opening text scanned for markers. The preamble
#: carries them; scanning further would pick up cross-references to *other*
#: amending laws quoted inside article bodies.
PREAMBLE_CHARS = 1200

#: Family-detection thresholds, calibrated on the corpus (see
#: ``reports/editions.md``). Containment — the share of the shorter article's
#: content words present in the longer — is used rather than sequence
#: similarity for two reasons: it is robust to the heavy OCR noise in this
#: corpus (labour law scored 0.559 by ``difflib`` ratio and 0.919 by
#: containment, for the same true family), and it is the right shape for
#: amendment, where the older text is largely a subset of the newer.
MIN_ARTICLES = 25
MIN_SHARED_ARTICLES = 20
MIN_SHARED_FRACTION = 0.6
MIN_CONTAINMENT = 0.90

#: Why 0.90 and not 0.85: the band below it is almost entirely Egypt's
#: successive constitutions (0.72-0.85), which are *distinct legal instruments*
#: rather than editions of one — and the same cluster contains a never-enacted
#: draft ("المشروع"). Ranking a draft as a newer edition of the constitution in
#: force would be exactly the error this module exists to prevent. Precision
#: over recall: an undetected family costs a missed comparison, a false family
#: costs a wrong "superseded" label on valid law.


@dataclass(frozen=True)
class EditionInfo:
    """Version evidence extracted from one document's preamble."""

    doc_id: str
    law_name: str
    claims_latest: bool = False
    #: ``(number, year)`` of the enacting law, if stated.
    issued: tuple[int, int] | None = None
    #: ``(number, year)`` pairs of amending laws named in the preamble.
    amendments: tuple[tuple[int, int], ...] = ()
    #: Which *distinct text* this document holds. Documents sharing a variant are
    #: the same edition published twice — doc_00177 and doc_02371 are identical
    #: copies of the amended Code of Procedure. Ranking must operate on variants,
    #: not documents, or a family with duplicated copies of its current edition
    #: looks like an unresolvable tie.
    variant: int = 0

    @property
    def has_evidence(self) -> bool:
        return bool(self.claims_latest or self.amendments)

    @property
    def recency_key(self) -> tuple:
        """Sort key — higher is more current. Only meaningful with evidence.

        Deliberately excludes ``issued``. The enacting year says when a statute
        was first passed, not which edition of it this document holds, and using
        it as a tie-breaker produced a false supersession: the rent-law family
        bundles several statutes, so one copy reported its enacting law as
        49/1977 and another as 52/1975 while both claimed to carry the latest
        amendments. Ordering those would have marked a valid text superseded on
        the strength of a different statute's date. Equal amendment evidence now
        leaves a family co-equal, which is what the corpus actually supports.
        """
        latest_amendment = max((y for _, y in self.amendments), default=0)
        return (int(self.claims_latest), latest_amendment)


@dataclass
class EditionFamily:
    """Documents holding the same statute at different amendment states."""

    family_id: str
    law_name: str
    #: Most current first when ``ranked``; corpus order otherwise.
    doc_ids: list[str]
    editions: list[EditionInfo] = field(default_factory=list)
    #: False when the version evidence does not single out one edition — members
    #: are co-equal and no "superseded" claim is made about any of them.
    ranked: bool = False
    #: Every document holding the current text. More than one when the current
    #: edition was published twice.
    current_doc_ids: list[str] = field(default_factory=list)

    @property
    def current_doc_id(self) -> str | None:
        return self.current_doc_ids[0] if self.current_doc_ids else None

    def is_current(self, doc_id: str) -> bool:
        """True when citing ``doc_id`` is defensible as the text in force.

        Unranked families answer True for every member: without evidence, no
        member can be called superseded.
        """
        return not self.ranked or doc_id in self.current_doc_ids

    def superseded_doc_ids(self) -> list[str]:
        if not self.ranked:
            return []
        return [d for d in self.doc_ids if d not in self.current_doc_ids]

    def to_dict(self) -> dict:
        return {
            "family_id": self.family_id,
            "law_name": self.law_name,
            "doc_ids": list(self.doc_ids),
            "ranked": self.ranked,
            "current_doc_ids": list(self.current_doc_ids),
            "editions": [asdict(e) for e in self.editions],
        }


def parse_edition(doc_id: str, law_name: str, preamble: str) -> EditionInfo:
    """Read version markers out of a document's opening text."""
    text = normalize_aggressive(preamble[:PREAMBLE_CHARS])
    amendments = tuple(
        (int(n), int(y)) for n, y in _AMENDED_BY.findall(text)
    )
    issued_all = [(int(n), int(y)) for n, y in _ISSUED_BY.findall(text)]
    # The enacting law is the earliest one named; later ones amend it.
    issued = min(issued_all, key=lambda p: p[1]) if issued_all else None
    return EditionInfo(
        doc_id=doc_id,
        law_name=law_name,
        claims_latest=bool(_CLAIMS_LATEST.search(text)),
        issued=issued,
        amendments=amendments,
    )


def rank_family(family_id: str, law_name: str,
                editions: list[EditionInfo]) -> EditionFamily:
    """Order a family by recency, or mark it co-equal when evidence is absent.

    Ranking is over **variants** — distinct texts — not documents. A family whose
    current edition happens to be published twice (doc_00177 and doc_02371 both
    hold the Code of Procedure as amended by law 76/2007) would otherwise look
    like a tie and be abandoned as unrankable.

    A family is ranked only when one variant strictly outranks every other. If
    two *different* texts carry equally strong evidence the corpus genuinely does
    not say which is in force, and saying so is better than picking one.
    """
    by_variant: dict[int, list[EditionInfo]] = {}
    for e in editions:
        by_variant.setdefault(e.variant, []).append(e)

    def variant_key(members: list[EditionInfo]) -> tuple:
        return max(m.recency_key for m in members)

    variants = sorted(by_variant.values(), key=variant_key, reverse=True)
    ordered = [e for group in variants for e in group]
    doc_ids = [e.doc_id for e in ordered]

    has_evidence = any(e.has_evidence for e in editions)
    # One variant means every document holds the same text — nothing to rank,
    # and nothing is superseded.
    distinct = len(variants) > 1
    strict = distinct and variant_key(variants[0]) > variant_key(variants[1])
    ranked = bool(has_evidence and strict)

    return EditionFamily(
        family_id, law_name, doc_ids, ordered, ranked,
        [e.doc_id for e in variants[0]] if ranked else [],
    )


class EditionRegistry:
    """Loaded view of ``data/processed/editions.json``."""

    def __init__(self, families: list[EditionFamily]):
        self.families = families
        self._by_doc: dict[str, EditionFamily] = {}
        for fam in families:
            for doc_id in fam.doc_ids:
                self._by_doc[doc_id] = fam

    def family_of(self, doc_id: str) -> EditionFamily | None:
        return self._by_doc.get(doc_id)

    def same_family(self, doc_a: str, doc_b: str) -> bool:
        """Whether two documents hold the same statute at different versions."""
        if doc_a == doc_b:
            return True
        fam = self._by_doc.get(doc_a)
        return fam is not None and fam is self._by_doc.get(doc_b)

    def is_current(self, doc_id: str) -> bool:
        fam = self._by_doc.get(doc_id)
        return True if fam is None else fam.is_current(doc_id)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps({"families": [f.to_dict() for f in self.families]},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "EditionRegistry":
        if not path.exists():
            return cls([])
        raw = json.loads(path.read_text(encoding="utf-8"))
        families = []
        for f in raw.get("families", []):
            editions = [
                EditionInfo(
                    doc_id=e["doc_id"], law_name=e["law_name"],
                    claims_latest=e["claims_latest"],
                    issued=tuple(e["issued"]) if e.get("issued") else None,
                    amendments=tuple(tuple(a) for a in e.get("amendments", ())),
                    variant=int(e.get("variant", 0)),
                )
                for e in f.get("editions", [])
            ]
            families.append(EditionFamily(
                f["family_id"], f["law_name"], list(f["doc_ids"]),
                editions, bool(f.get("ranked", False)),
                list(f.get("current_doc_ids", [])),
            ))
        return cls(families)
