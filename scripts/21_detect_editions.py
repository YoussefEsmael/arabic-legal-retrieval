"""Detect edition families: the same statute recurring as amended texts.

    python scripts/21_detect_editions.py
    python scripts/21_detect_editions.py --min-containment 0.85   # sweep

Writes ``data/processed/editions.json`` (consumed at eval and retrieval time)
and ``reports/editions.md``.

Two documents are the same statute when they share a substantial run of article
numbers *and* those articles hold substantially the same text. Article numbers
alone are not enough — the Civil Code and the Code of Procedure share 342 of
them by pure coincidence.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import random
import re
import sys
from dataclasses import replace

from arabic_legal_rag import config as C
from arabic_legal_rag import editions as E
from arabic_legal_rag.arabic import normalize_aggressive
from arabic_legal_rag.chunking.base import read_chunks

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

OUT_JSON = C.PROCESSED_DIR / "editions.json"
OUT_MD = C.REPORTS_DIR / "editions.md"

_NON_ARABIC = re.compile(r"[^ء-ي\s]")


def content_tokens(text: str) -> frozenset[str]:
    """Content words, punctuation and digits stripped.

    Digits go because this corpus uses "0" as a full stop in places, and
    article numbers would otherwise inflate the overlap between unrelated laws.
    """
    return frozenset(
        w for w in _NON_ARABIC.sub(" ", normalize_aggressive(text)).split()
        if len(w) > 2
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-containment", type=float, default=E.MIN_CONTAINMENT)
    ap.add_argument("--sample", type=int, default=40,
                    help="shared articles compared per candidate pair")
    ap.add_argument("--chunks", default=None, help="chunk jsonl (default: article)")
    args = ap.parse_args()

    cfg = C.SHIPPED
    path = C.PROCESSED_DIR / args.chunks if args.chunks else cfg.chunks_path
    chunks = read_chunks(path)
    print(f"{len(chunks):,} chunks from {path.name}")

    arts: dict[str, dict[str, frozenset[str]]] = collections.defaultdict(dict)
    preamble: dict[str, str] = collections.defaultdict(str)
    law_name: dict[str, str] = {}
    for c in chunks:
        law_name.setdefault(c.doc_id, c.law_name)
        if len(preamble[c.doc_id]) < E.PREAMBLE_CHARS:
            preamble[c.doc_id] += " " + c.text
        if c.segment_kind != "article" or not c.article_label:
            continue
        for n in re.findall(r"\d+", c.article_label):
            arts[c.doc_id].setdefault(n, content_tokens(c.text))

    big = {d: a for d, a in arts.items() if len(a) >= E.MIN_ARTICLES}
    print(f"{len(big)} documents with >= {E.MIN_ARTICLES} numbered articles")

    rng = random.Random(0)

    def containment(d1: str, d2: str) -> float:
        shared = sorted(set(arts[d1]) & set(arts[d2]), key=int)
        if len(shared) > args.sample:
            shared = rng.sample(shared, args.sample)
        vals = []
        for a in shared:
            A, B = arts[d1][a], arts[d2][a]
            if A and B:
                vals.append(len(A & B) / min(len(A), len(B)))
        return sum(vals) / len(vals) if vals else 0.0

    pairs: list[tuple[float, str, str, int]] = []
    for d1, d2 in itertools.combinations(sorted(big), 2):
        s1, s2 = set(big[d1]), set(big[d2])
        shared = len(s1 & s2)
        if shared < E.MIN_SHARED_ARTICLES:
            continue
        if shared / min(len(s1), len(s2)) < E.MIN_SHARED_FRACTION:
            continue
        pairs.append((containment(d1, d2), d1, d2, shared))
    print(f"{len(pairs)} candidate pairs by article-number overlap")

    accepted = [p for p in pairs if p[0] >= args.min_containment]
    print(f"{len(accepted)} accepted at containment >= {args.min_containment}")

    # Union-find over accepted pairs.
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for _, d1, d2, _ in accepted:
        union(d1, d2)

    groups: dict[str, list[str]] = collections.defaultdict(list)
    for doc in parent:
        groups[find(doc)].append(doc)

    #: Containment above which two documents hold the *same* text, not two
    #: editions of it. Set just under 1.0 rather than at it because transcription
    #: noise costs a token here and there even between copies of one scrape.
    SAME_TEXT = 0.995

    def variants_of(docs: list[str]) -> dict[str, int]:
        """Assign each document an index identifying its distinct text."""
        reps: list[str] = []
        out: dict[str, int] = {}
        for d in docs:
            for i, rep in enumerate(reps):
                if containment(d, rep) >= SAME_TEXT:
                    out[d] = i
                    break
            else:
                out[d] = len(reps)
                reps.append(d)
        return out

    families = []
    for i, (_, docs) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        docs = sorted(docs)
        variant = variants_of(docs)
        infos = [
            replace(E.parse_edition(d, law_name[d], preamble[d]), variant=variant[d])
            for d in docs
        ]
        # Name the family after its longest title — the fuller one is usually
        # the descriptive "قانون المرافعات المدنية والتجارية" rather than "عمل".
        title = max((law_name[d] for d in docs), key=len)
        families.append(E.rank_family(f"fam_{i:03d}", title, infos))

    registry = E.EditionRegistry(families)
    registry.save(OUT_JSON)

    n_ranked = sum(1 for f in families if f.ranked)
    n_docs = sum(len(f.doc_ids) for f in families)
    print(f"\n{len(families)} families covering {n_docs} documents "
          f"({n_ranked} ranked, {len(families)-n_ranked} co-equal)")

    lines = [
        "# Edition families — the same statute at different amendment states",
        "",
        "Egyptian statutes recur in this corpus as successive amended texts, not "
        "as redundant copies. They are kept and ranked, never merged: citing a "
        "superseded article is a worse failure than returning nothing.",
        "",
        f"- Documents with >= {E.MIN_ARTICLES} numbered articles: **{len(big)}**",
        f"- Candidate pairs by article-number overlap: **{len(pairs)}**",
        f"- Accepted at containment >= {args.min_containment}: **{len(accepted)}**",
        f"- Families: **{len(families)}** over **{n_docs}** documents "
        f"({n_ranked} ranked by version evidence, {len(families)-n_ranked} co-equal)",
        "",
        "## Why containment, and why 0.90",
        "",
        "Similarity is measured as *containment* — the share of the shorter "
        "article's content words present in the longer. Sequence-ratio "
        "similarity scored the labour-law family at 0.559, below any usable "
        "threshold, because this corpus carries heavy transcription noise "
        "(`ذادت` for `زادت`, `0` used as a full stop). The same pair scores "
        "**0.919** by containment. Containment is also the right shape for "
        "amendment: the older text is largely a subset of the newer.",
        "",
        "The band below 0.90 is almost entirely Egypt's successive "
        "constitutions (0.72-0.85), which are distinct legal instruments rather "
        "than editions of one — and that cluster includes a never-enacted draft "
        "(`المشروع`). Ranking a draft as a newer edition of the constitution in "
        "force is precisely the error this module exists to prevent, so the "
        "threshold buys precision at the cost of recall.",
        "",
        "## Families",
        "",
        "| family | law | documents | ranked | current edition(s) |",
        "|---|---|---|---|---|",
    ]
    for f in families:
        mark = "yes" if f.ranked else "**co-equal**"
        cur = ", ".join(f"`{d}`" for d in f.current_doc_ids) or "—"
        n_var = len({e.variant for e in f.editions})
        lines.append(
            f"| `{f.family_id}` | {f.law_name[:44]} | {len(f.doc_ids)} "
            f"({n_var} distinct) | {mark} | {cur} |"
        )

    lines += [
        "",
        "## Version evidence per document",
        "",
        "| doc | law | claims latest | issued | amendments |",
        "|---|---|---|---|---|",
    ]
    for f in families:
        for e in f.editions:
            iss = f"{e.issued[0]}/{e.issued[1]}" if e.issued else "—"
            am = ", ".join(f"{n}/{y}" for n, y in e.amendments) or "—"
            lines.append(
                f"| `{e.doc_id}` | {e.law_name[:34]} | "
                f"{'**yes**' if e.claims_latest else 'no'} | {iss} | {am} |"
            )

    lines += [
        "",
        "## Co-equal families",
        "",
        "No member carries a version marker, so none can be called superseded. "
        "Retrieval expresses no preference between them and the eval accepts any "
        "of them as the current text — an honest \"unknown\" rather than an "
        "invented ordering.",
        "",
    ]
    for f in families:
        if not f.ranked:
            lines.append(f"- `{f.family_id}` {f.law_name[:50]} — "
                         f"{', '.join(f'`{d}`' for d in f.doc_ids)}")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {OUT_JSON}\n-> {OUT_MD}")


if __name__ == "__main__":
    main()
