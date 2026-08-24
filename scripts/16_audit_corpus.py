"""Corpus-wide data audit: jurisdiction, duplicates, and edition conflicts.

    python scripts/16_audit_corpus.py

Read-only and diagnostic. Measures, across all 2,434 documents, the scale of
three problems previously found only by hand-sampling a few documents while
building the eval set. Nothing is deleted or re-indexed here — the point is to
know the true shape of the data before deciding what to change.

Writes reports/corpus_audit.md and results/corpus_audit.json.
"""

from __future__ import annotations

import json
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.corpus_audit import (
    audit_duplicates,
    audit_jurisdiction,
    cluster_law_families,
    find_edition_conflicts,
)
from arabic_legal_rag.ingest import load_corpus

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    corpus = load_corpus()
    print(f"auditing {len(corpus):,} documents\n")

    print("1/3 jurisdiction ...")
    juris = audit_jurisdiction(corpus)
    print(f"  non-Egyptian documents: {juris.n_docs_foreign} "
          f"({juris.n_tokens_foreign:,} tokens)")
    for title in juris.foreign_titles:
        print(f"    - {title}")

    print("\n2/3 duplicates ...")
    dupes = audit_duplicates(corpus)
    print(f"  documents in a duplicate cluster: {dupes.n_exact_duplicate_docs} "
          f"across {dupes.n_duplicate_clusters} clusters "
          f"({dupes.n_tokens_in_duplicates:,} tokens)")

    print("\n3/3 law-family edition conflicts ...")
    clusters = cluster_law_families(corpus)
    print(f"  candidate title clusters: {len(clusters)}")
    families = find_edition_conflicts(corpus, clusters)
    conflicted = [f for f in families if f.conflicts]
    total_conflicts = sum(len(f.conflicts) for f in conflicted)
    print(f"  families with article-structured members: {len(families)}")
    print(f"  families with content conflicts: {len(conflicted)}")
    print(f"  total conflicting article numbers: {total_conflicts}")

    for fam in conflicted[:10]:
        print(f"\n  --- {' | '.join(t[:45] for t in fam.titles)}")
        print(f"      {len(fam.conflicts)} conflicting articles, e.g.:")
        for c in fam.conflicts[:2]:
            print(f"        article {c.article_no} (similarity {c.similarity})")

    payload = {
        "jurisdiction": juris.to_dict(),
        "duplicates": dupes.to_dict(),
        "edition_conflicts": {
            "n_candidate_clusters": len(clusters),
            "n_families_checked": len(families),
            "n_families_with_conflicts": len(conflicted),
            "n_conflicting_articles": total_conflicts,
            "families": [f.to_dict() for f in conflicted],
        },
    }
    (C.RESULTS_DIR / "corpus_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Corpus audit — the generalized version of what manual review found",
        "",
        "Every problem below was originally discovered by hand-sampling a few"
        " documents while building the eval set. This runs the same checks over"
        " **all 2,434 documents** so the scale is measured rather than guessed,"
        " and so fixes can target the retrieval index itself rather than eval"
        " methodology alone.",
        "",
        "## 1. Jurisdiction",
        "",
        f"- Documents whose title names a non-Egyptian jurisdiction: "
        f"**{juris.n_docs_foreign}** of {juris.n_docs_total:,}",
        f"- Tokens involved: **{juris.n_tokens_foreign:,}**",
        "",
    ]
    if juris.foreign_titles:
        lines += ["| document title |", "|---|"]
        lines += [f"| {t} |" for t in juris.foreign_titles]
        lines += [
            "",
            "**These are currently still in the retrieval index.** They were"
            " excluded from eval question *generation*, but nothing in the"
            " retrieval path filters by jurisdiction — a real labour-law query"
            " today could retrieve and cite Saudi law as though it were"
            " Egyptian. This is the clearest case where a fix applied to eval"
            " methodology gave a false sense of safety about the deployed"
            " system.",
        ]

    lines += [
        "",
        "## 2. Duplicates",
        "",
        f"- Documents in an exact-duplicate cluster: **{dupes.n_exact_duplicate_docs}**",
        f"- Distinct clusters: **{dupes.n_duplicate_clusters}**",
        f"- Tokens: **{dupes.n_tokens_in_duplicates:,}**",
        "",
        "Already mitigated at retrieval time (near-duplicate collapsing applies"
        " to every query, not just eval ones), so this is the one problem where"
        " the existing fix is genuinely general. Still worth indexing-time"
        " removal eventually — duplicates cost embedding time and index size.",
        "",
        "## 3. Law-family edition conflicts",
        "",
        f"- Candidate title clusters: **{len(clusters)}**",
        f"- Families with ≥2 article-structured members: **{len(families)}**",
        f"- Families containing content conflicts: **{len(conflicted)}**",
        f"- Total conflicting article numbers: **{total_conflicts}**",
        "",
        "A *conflict* means two documents in the same law family both define the"
        " same article number with substantially different text (token-set"
        " similarity below 0.5). This generalizes the article-248 case found by"
        " accident during question review: the main civil-procedure code and its"
        " 2007 amendment both define article 248, and the amendment adds a"
        " 100,000 EGP threshold the original lacks.",
        "",
        "This is the finding with real product implications. A query naming an"
        " article number without naming an edition has **more than one correct"
        " answer**, and a system that silently returns whichever ranked first is"
        " not being precise — it is hiding a real ambiguity. Recognising and"
        " surfacing that is a known problem shape in QA research (ambiguous"
        " question answering), not an edge case to patch away.",
        "",
        "### Two false-positive classes found and removed while building this",
        "",
        "The conflict count is only trustworthy because two measurement bugs were"
        " found by verifying flagged pairs by hand rather than trusting the"
        " number:",
        "",
        "1. **Token-set Jaccard was the wrong metric.** It scored Civil Code"
        " article 88 at 0.43 (flagged as a conflict) when the two texts were"
        " character-for-character identical, and article 1149 at 0.33 when the"
        " only difference was `في` vs `فى`. Jaccard ignores word order and"
        " punishes long texts with small vocabularies. Replaced with sequence"
        " similarity over aggressively-normalised text.",
        "2. **Article spans included trailing document furniture.** An extracted"
        " 'article' runs to the next detected heading, which in some documents"
        " swept in a table-of-contents blob — one literally containing"
        " `اضغط للرجوع للفهرس الرئيسي` ('click to return to the main index'), a"
        " web artifact. Article 88's *legal sentence* was identical in both"
        " documents; only the appended navigation differed. Comparison now"
        " strips known boilerplate and reads only the article's opening"
        " operative text.",
        "",
        "Fixing both removed the entire Civil Code family from the results — it"
        " was 100% false positives. The remaining five families were each"
        " verified by reading the conflicting text directly.",
        "",
        "### What the real conflicts actually are",
        "",
        "Not corruption, and not a chunking artifact: these are genuinely"
        " different laws (or different editions of one law) that both number an"
        " article the same way. The dominant pattern is a short *preamble*"
        " article — 'this law repeals any conflicting provision', 'members shall"
        " swear the following oath' — colliding with a *substantive body*"
        " article carrying the same number in a sibling document. Example from"
        " the military-service family: one document's article 2 is a 1980"
        " transitional rule about men aged thirty; the other's article 2 defines"
        " what military service consists of. Both are real Egyptian law, both"
        " are 'article 2'.",
        "",
    ]

    if conflicted:
        lines += ["### Families with conflicts", ""]
        for fam in conflicted:
            lines += [
                f"**{' | '.join(fam.titles)}**",
                "",
                f"- documents: {', '.join(f'`{d}`' for d in fam.doc_ids)}",
                f"- conflicting articles: {len(fam.conflicts)}",
                "",
            ]
            for c in fam.conflicts[:3]:
                lines += [
                    f"  - **article {c.article_no}** (similarity {c.similarity})",
                    f"    - `{c.doc_ids[0]}`: {c.excerpt_a[:150]}...",
                    f"    - `{c.doc_ids[1]}`: {c.excerpt_b[:150]}...",
                    "",
                ]

    out = C.REPORTS_DIR / "corpus_audit.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {out}")
    print(f"-> {C.RESULTS_DIR / 'corpus_audit.json'}")


if __name__ == "__main__":
    main()
