"""Corpus-wide data-quality audit — the generalized version of what manual review found.

**Why this module exists.** Every real problem found in this project so far —
Saudi labour law inside an "Egyptian" corpus, two documents both claiming to be
"article 248" of civil procedure law with different substantive content, exact
duplicates — was discovered by manually sampling a handful of documents while
building the eval set. Each fix so far protected only the eval set, not the
deployed retrieval index: the Saudi documents excluded from ``domain_seed.py``
are still sitting in ``indexes/article_640_120``, reachable by any real query.

This module runs those same checks over the **entire** corpus, once, so the
scale of each problem is measured rather than guessed at, and so a fix can be
applied to the index itself rather than to eval methodology alone.

Three checks:

1. **Jurisdiction** — reuses ``evaluation.domain_seed.is_egyptian`` (the same
   function, not a reimplementation) but applies it to all 2,434 documents
   instead of only domain-classified ones.
2. **Duplicates** — exact-text clusters, corpus-wide.
3. **Law-family edition conflicts** — the new check. Groups documents whose
   titles suggest they are different editions/amendments of the same
   underlying law (e.g. ``قانون X`` and ``تعديل قانون X``), then checks whether
   they disagree at overlapping article numbers. This is the general form of
   the article-248 discovery: not "did I happen to notice this one," but "does
   it happen anywhere else in the corpus."
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import pandas as pd

from .arabic import normalize_aggressive, normalize_light
from .chunking.segment import find_article_candidates, validate_article_sequence
from .evaluation.domain_seed import is_egyptian

# --------------------------------------------------------------------------
# 1. Jurisdiction
# --------------------------------------------------------------------------


@dataclass
class JurisdictionAudit:
    n_docs_total: int
    n_docs_foreign: int
    n_tokens_foreign: int
    foreign_titles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def audit_jurisdiction(corpus: pd.DataFrame) -> JurisdictionAudit:
    if corpus.empty:
        return JurisdictionAudit(0, 0, 0, [])
    flagged = corpus[~corpus.law_name.fillna("").map(is_egyptian)]
    return JurisdictionAudit(
        n_docs_total=len(corpus),
        n_docs_foreign=len(flagged),
        n_tokens_foreign=int(flagged.tokens.sum()) if len(flagged) else 0,
        foreign_titles=sorted(flagged.law_name.unique().tolist()) if len(flagged) else [],
    )


# --------------------------------------------------------------------------
# 2. Duplicates
# --------------------------------------------------------------------------


@dataclass
class DuplicateAudit:
    n_docs_total: int
    n_exact_duplicate_docs: int
    n_duplicate_clusters: int
    n_tokens_in_duplicates: int

    def to_dict(self) -> dict:
        return asdict(self)


def audit_duplicates(corpus: pd.DataFrame) -> DuplicateAudit:
    if corpus.empty:
        return DuplicateAudit(0, 0, 0, 0)
    keys = corpus.text.fillna("").map(lambda t: normalize_aggressive(t)[:1000])
    counts = keys.value_counts()
    dup_keys = counts[counts > 1]
    is_dup = keys.isin(dup_keys.index)
    return DuplicateAudit(
        n_docs_total=len(corpus),
        n_exact_duplicate_docs=int(is_dup.sum()),
        n_duplicate_clusters=int(len(dup_keys)),
        n_tokens_in_duplicates=int(corpus.loc[is_dup, "tokens"].sum()),
    )


# --------------------------------------------------------------------------
# 3. Law-family edition conflicts — the generalized "article 248" check
# --------------------------------------------------------------------------

#: Words that mark a title as describing a *relationship to* another law
#: (amendment, executive regulation) rather than being a freestanding law.
_RELATION_MARKERS = ("تعديل", "المعدل", "اللائحة التنفيذية", "لائحة تنفيذية")

_STOPWORDS_IN_TITLES = frozenset(
    "قانون رقم لسنة بشان بشأن فى في من علي على و ال".split()
)


def _title_keywords(law_name: str) -> set[str]:
    normalized = normalize_light(law_name.replace("_", " "))
    for marker in _RELATION_MARKERS:
        normalized = normalized.replace(marker, " ")
    tokens = re.findall(r"[ء-ي]+", normalized)
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS_IN_TITLES}


def cluster_law_families(
    corpus: pd.DataFrame, min_shared_keywords: int = 2
) -> list[list[str]]:
    """Group doc_ids whose titles share enough distinctive vocabulary to plausibly
    be the same underlying law in different editions.

    Deliberately crude (keyword-overlap, not embeddings): this needs to be
    auditable by a human reading the clusters it produces, and a title-overlap
    heuristic is checkable at a glance in a way a learned similarity score is
    not. False positives are cheap here — the next stage (conflict detection)
    discards any cluster whose members don't actually share article numbers.
    """
    if corpus.empty:
        return []
    rows = [
        (row.doc_id, row.law_name, _title_keywords(row.law_name or ""))
        for row in corpus.itertuples()
    ]
    rows = [r for r in rows if len(r[2]) >= min_shared_keywords]

    clusters: list[list[str]] = []
    used: set[str] = set()
    for i, (doc_id, _, kws) in enumerate(rows):
        if doc_id in used:
            continue
        group = [doc_id]
        used.add(doc_id)
        for j in range(i + 1, len(rows)):
            other_id, _, other_kws = rows[j]
            if other_id in used:
                continue
            overlap = len(kws & other_kws)
            if overlap >= min_shared_keywords and overlap >= 0.6 * min(
                len(kws), len(other_kws)
            ):
                group.append(other_id)
                used.add(other_id)
        if len(group) > 1:
            clusters.append(group)
    return clusters


@dataclass
class EditionConflict:
    article_no: str
    doc_ids: list[str]
    #: Normalised token-overlap between the two texts. Low = genuinely
    #: different content at the same article number, not just re-typeset.
    similarity: float
    excerpt_a: str
    excerpt_b: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LawFamily:
    doc_ids: list[str]
    titles: list[str]
    conflicts: list[EditionConflict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "doc_ids": self.doc_ids,
            "titles": self.titles,
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


#: Navigational / table-of-contents debris that some corpus documents append
#: after an article's actual text. Found while investigating a false-positive
#: conflict on Civil Code article 88: the legal sentence was character-identical
#: in both documents, but one appended a TOC blob containing a literal "click to
#: return to the main index" web artifact, which tanked the similarity score.
_BOILERPLATE_MARKERS = (
    "اضغط للرجوع",
    "الفهرس الرييسي",
    "الفهرس الرئيسي",
    "القسم الاول الالتزامات",
    "الكتاب الاول الالتزامات بوجه عام",
)

#: Only the first this many normalised characters of an article are compared.
#: An article's operative rule is stated up front; trailing material is
#: overwhelmingly structural headings and navigation, not substantive law.
_COMPARE_CHARS = 400


def _article_core(text: str) -> str:
    """Strip trailing TOC/navigation debris and cap length, so comparison sees
    the article's actual legal content rather than whatever document furniture
    happened to follow it before the next heading."""
    normalized = normalize_aggressive(text)
    cut = len(normalized)
    for marker in _BOILERPLATE_MARKERS:
        pos = normalized.find(normalize_aggressive(marker))
        if pos > 0:
            cut = min(cut, pos)
    return normalized[:cut][:_COMPARE_CHARS]


def _text_similarity(a: str, b: str) -> float:
    """Similarity between two versions of the same article number.

    Uses ``difflib`` over aggressively-normalised *character* sequences rather
    than token-set Jaccard. Jaccard was tried first and was too noisy to trust:
    it scored Civil Code article 88 at 0.43 — flagging it as a "conflict" —
    when the two texts were character-for-character identical, and scored
    article 1149 at 0.33 when the only difference was ``في`` vs ``فى`` (a
    dotted-yaa spelling variant). Token-set overlap punishes long texts with
    small vocabularies and ignores ordering entirely, so near-identical legal
    prose scored deceptively low.

    Aggressive normalisation already folds the orthographic variants, and
    sequence ratio respects word order, so genuinely-identical-but-retypeset
    articles now score ~1.0 and only real substantive divergence scores low.
    """
    import difflib

    na, nb = _article_core(a), _article_core(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _articles_by_number(text: str) -> dict[str, str]:
    candidates = validate_article_sequence(find_article_candidates(text))
    out: dict[str, str] = {}
    for i, c in enumerate(candidates):
        end = candidates[i + 1].start if i + 1 < len(candidates) else len(text)
        out[str(c.number)] = text[c.start:end]
    return out


def find_edition_conflicts(
    corpus: pd.DataFrame, clusters: list[list[str]], similarity_threshold: float = 0.5
) -> list[LawFamily]:
    """For each title cluster, check overlapping article numbers for content
    conflicts. Returns only clusters that actually have >=2 documents with
    detectable article structure — clusters of ruling-compilation documents
    (no ``مادة N`` headings) produce no conflicts and are dropped."""
    text_by_doc = dict(zip(corpus.doc_id, corpus.text.fillna("")))
    title_by_doc = dict(zip(corpus.doc_id, corpus.law_name.fillna("")))

    families: list[LawFamily] = []
    for cluster in clusters:
        articles_by_doc = {
            doc_id: _articles_by_number(text_by_doc.get(doc_id, ""))
            for doc_id in cluster
        }
        structured = {d: a for d, a in articles_by_doc.items() if len(a) >= 3}
        if len(structured) < 2:
            continue

        conflicts: list[EditionConflict] = []
        doc_ids = list(structured)
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                a_id, b_id = doc_ids[i], doc_ids[j]
                shared_numbers = set(structured[a_id]) & set(structured[b_id])
                for num in shared_numbers:
                    text_a, text_b = structured[a_id][num], structured[b_id][num]
                    sim = _text_similarity(text_a, text_b)
                    if sim < similarity_threshold:
                        conflicts.append(
                            EditionConflict(
                                article_no=num,
                                doc_ids=[a_id, b_id],
                                similarity=round(sim, 3),
                                excerpt_a=text_a[:200],
                                excerpt_b=text_b[:200],
                            )
                        )

        families.append(
            LawFamily(
                doc_ids=list(structured),
                titles=[title_by_doc[d] for d in structured],
                conflicts=conflicts,
            )
        )

    return families
