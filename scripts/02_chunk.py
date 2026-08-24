"""Day 1-2: build chunk sets for each strategy and report on them.

    python scripts/02_chunk.py --strategy fixed
    python scripts/02_chunk.py --strategy article
    python scripts/02_chunk.py --strategy both --inspect

Writes data/processed/chunks_<slug>.jsonl and reports/chunking_<slug>.md.
``--inspect`` prints side-by-side examples of what each strategy did to the same
document, which is the material for the README's chunking justification.
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
import time
from collections import Counter

from arabic_legal_rag import config as C
from arabic_legal_rag.chunking import build_chunks, write_chunks
from arabic_legal_rag.chunking.base import read_chunks
from arabic_legal_rag.ingest import load_corpus

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def report(slug: str, chunks: list, elapsed: float) -> None:
    lengths = [c.n_tokens for c in chunks]
    kinds = Counter(c.segment_kind for c in chunks)
    with_citation = sum(1 for c in chunks if c.article_label or c.ruling_ref)
    with_section = sum(1 for c in chunks if c.section_path)

    lines = [
        f"# Chunking report — `{slug}`",
        "",
        f"- Chunks: **{len(chunks):,}**",
        f"- Build time: {elapsed:.1f}s",
        f"- Documents covered: {len({c.doc_id for c in chunks}):,}",
        "",
        "## Tokens per chunk",
        "",
        "| min | p10 | median | mean | p90 | p99 | max |",
        "|---|---|---|---|---|---|---|",
        "| {} | {} | {} | {:.0f} | {} | {} | {} |".format(
            min(lengths),
            int(st.quantiles(lengths, n=10)[0]),
            int(st.median(lengths)),
            st.mean(lengths),
            int(st.quantiles(lengths, n=10)[8]),
            int(sorted(lengths)[int(len(lengths) * 0.99)]),
            max(lengths),
        ),
        "",
        "## Provenance recoverable from the chunk alone",
        "",
        "| property | chunks | share |",
        "|---|---|---|",
        f"| carries an article/ruling citation | {with_citation:,} | "
        f"{with_citation/len(chunks)*100:.1f}% |",
        f"| carries a باب/فصل section path | {with_section:,} | "
        f"{with_section/len(chunks)*100:.1f}% |",
        "",
        "A chunk that cannot name its own source cannot be cited in an answer,"
        " and cannot be checked by a reader. This row is the practical difference"
        " between the two strategies.",
        "",
        "## Segment kinds",
        "",
        "| kind | count |",
        "|---|---|",
    ]
    for kind, n in kinds.most_common():
        lines.append(f"| {kind} | {n:,} |")

    path = C.REPORTS_DIR / f"chunking_{slug}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  report -> {path}")

    print(f"  chunks={len(chunks):,}  median_tokens={int(st.median(lengths))}  "
          f"max={max(lengths)}  cited={with_citation/len(chunks)*100:.1f}%")


def run(strategy: str, force: bool) -> None:
    df = load_corpus()
    cfg = C.ChunkConfig(strategy=strategy)
    slug = cfg.slug()
    out = C.PROCESSED_DIR / f"chunks_{slug}.jsonl"

    if out.exists() and not force:
        print(f"[{strategy}] {out.name} exists, re-reporting (use --force to rebuild)")
        chunks = read_chunks(out)
        report(slug, chunks, 0.0)
        return

    print(f"[{strategy}] chunking {len(df):,} documents ...")
    t0 = time.time()
    chunks = list(build_chunks(df, cfg))
    elapsed = time.time() - t0
    write_chunks(chunks, out)
    print(f"  wrote {len(chunks):,} chunks -> {out}")
    report(slug, chunks, elapsed)


def inspect(doc_index: int) -> None:
    """Show what each strategy does to the same document, and save it.

    The saved markdown is the concrete "here is what fixed chunking broke"
    exhibit the README needs — an assertion about chunking is worth much less
    than a side-by-side a reader can check.
    """
    from arabic_legal_rag.chunking import chunk_document_article, chunk_document_fixed

    df = load_corpus()
    row = df.iloc[doc_index]
    header = f"doc {row.doc_id} | {row.law_name} | {row.tokens:,} tokens"
    print(f"\n=== {header} ===\n")

    md = [
        "# Chunking strategies, same document",
        "",
        f"Source: `{row.doc_id}` — {row.law_name} ({row.tokens:,} tokens).",
        "",
        "Read the `END` line of each fixed-size chunk. That is where a 512-token"
        " window happened to fall, which is unrelated to where the law actually"
        " changes subject.",
        "",
    ]

    for name, fn, cfg in [
        ("FIXED", chunk_document_fixed, C.ChunkConfig(strategy="fixed")),
        ("ARTICLE", chunk_document_article, C.ChunkConfig(strategy="article")),
    ]:
        cs = fn(row.doc_id, row.law_name, list(row.categories), row.text, cfg)
        print(f"--- {name}: {len(cs)} chunks ---")
        md += [f"## {name} — {len(cs)} chunks", ""]
        for c in cs[:3]:
            print(f"  [{c.citation()}]  ({c.n_tokens} tok)")
            print(f"    START: {c.text[:110]}")
            print(f"    END  : ...{c.text[-110:]}")
            md += [
                f"**`{c.citation()}`** — {c.n_tokens} tokens",
                "",
                "```text",
                f"START: {c.text[:160]}",
                f"END  : ...{c.text[-160:]}",
                "```",
                "",
            ]
        print()

    path = C.REPORTS_DIR / "chunking_comparison.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print(f"  comparison -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fixed", "article", "both"], default="both")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--inspect", type=int, nargs="?", const=3, default=None,
                    help="print a side-by-side comparison for document N")
    args = ap.parse_args()

    strategies = ["fixed", "article"] if args.strategy == "both" else [args.strategy]
    for s in strategies:
        run(s, args.force)

    if args.inspect is not None:
        inspect(args.inspect)


if __name__ == "__main__":
    main()
