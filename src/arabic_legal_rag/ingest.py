"""Corpus loading and data-quality inspection.

Day-1 discipline from the spec: *read the actual data before trusting the
schema*. The profiling here is not decoration — the article-boundary chunker in
``chunking/article.py`` is built directly from what this module reports about
how article markers are actually written in this corpus.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .arabic import arabic_ratio, normalize_light
from . import config as C


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_corpus(force: bool = False) -> pd.DataFrame:
    """Load the Egyptian legal corpus, caching a local parquet snapshot.

    The parquet snapshot means eval runs are reproducible even if the upstream
    dataset changes, and it keeps `datasets` off the hot path.
    """
    if C.CORPUS_PARQUET.exists() and not force:
        return pd.read_parquet(C.CORPUS_PARQUET)

    from datasets import load_dataset

    ds = load_dataset(C.CORPUS_DATASET)["train"]
    df = ds.to_pandas()
    df["categories"] = df["categories"].apply(
        lambda v: list(v) if v is not None else []
    )
    df.insert(0, "doc_id", [f"doc_{i:05d}" for i in range(len(df))])
    df.to_parquet(C.CORPUS_PARQUET, index=False)
    return df


def load_instructions(force: bool = False) -> pd.DataFrame:
    """Load the instruction-following dataset used to *seed* the eval set."""
    if C.INSTRUCT_PARQUET.exists() and not force:
        return pd.read_parquet(C.INSTRUCT_PARQUET)

    from datasets import load_dataset

    df = load_dataset(C.INSTRUCT_DATASET)["train"].to_pandas()
    df.to_parquet(C.INSTRUCT_PARQUET, index=False)
    return df


# --------------------------------------------------------------------------
# Article-marker discovery
# --------------------------------------------------------------------------

#: Structural markers, as they are *actually* written in this corpus.
#:
#: Two facts discovered by inspection, both of which shaped the chunker:
#:
#: 1. The corpus contains **zero newline characters** — every document is one
#:    unbroken ~15k-character run. Any pattern anchored to line starts matches
#:    nothing. Structure has to be recovered from inline markers alone.
#: 2. ``مادة`` appears in two grammatically distinct roles: as an article
#:    *heading* (bare, "مادة 5 يعاقب...") and as a cross-reference to another
#:    law (definite, "المادة 549 من القانون المدني"). Splitting on the latter
#:    shreds documents at citations. See ``chunking/segment.py``.
ARTICLE_MARKER_PATTERNS: dict[str, str] = {
    # Article headings: bare مادة, typically preceded by sentence-end or bracket.
    "mada_bare_num": r"(?<![ا-ي])ماد[ةه]\s*\(?\s*[0-9٠-٩]+",
    "mada_bracketed": r"[\[(]\s*ماد[ةه]\s*[0-9٠-٩]+\s*[\])]",
    "mada_mukarrar": r"(?<![ا-ي])ماد[ةه]\s*\(?\s*[0-9٠-٩]+\s*\)?\s*مكرر",
    # Cross-references, NOT headings.
    "almada_ref": r"(?<![ا-ي])الماد[ةه]\s*\(?\s*[0-9٠-٩]+",
    "almada_ref_min": r"(?<![ا-ي])الماد[ةه]\s*\(?\s*[0-9٠-٩]+\s*\)?\s*من",
    # Court-ruling segment boundaries (the corpus' second genre).
    "taan_ruling": r"(?<![ا-ي])الطعن\s+رقم\s*[0-9٠-٩]+\s*لسنة\s*[0-9٠-٩]+",
    # Hierarchy headers.
    "bab": r"(?<![ا-ي])الباب\s+ال[ا-ي]{3,}",
    "fasl": r"(?<![ا-ي])الفصل\s+ال[ا-ي]{3,}",
    "far3": r"(?<![ا-ي])الفرع\s+ال[ا-ي]{3,}",
    "kitab": r"(?<![ا-ي])الكتاب\s+ال[ا-ي]{3,}",
}


@dataclass
class CorpusProfile:
    n_docs: int
    n_tokens: int
    token_stats: dict[str, float]
    law_names: int
    categories: Counter
    marker_doc_coverage: dict[str, float]
    marker_total_hits: dict[str, int]
    empty_docs: list[str]
    low_arabic_docs: list[str]
    duplicate_texts: int
    docs_with_newlines: int
    mean_chars: float
    genre_mix: dict[str, float]

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["categories"] = dict(self.categories.most_common())
        return d


def profile_corpus(df: pd.DataFrame, sample_arabic_ratio: int = 300) -> CorpusProfile:
    """Compute the data-quality report. Cheap enough to run on the full corpus."""
    texts = df["text"].fillna("")
    tokens = df["tokens"].astype(int)

    marker_coverage: dict[str, float] = {}
    marker_hits: dict[str, int] = {}
    for name, pattern in ARTICLE_MARKER_PATTERNS.items():
        rx = re.compile(pattern)
        counts = texts.map(lambda t, rx=rx: len(rx.findall(t)))
        marker_hits[name] = int(counts.sum())
        marker_coverage[name] = float((counts > 0).mean())

    empty = df.loc[texts.str.strip().str.len() < 200, "doc_id"].tolist()

    sample = df.head(sample_arabic_ratio)
    low_arabic = [
        row.doc_id
        for row in sample.itertuples()
        if arabic_ratio(row.text[:5000]) < 0.5
    ]

    rx_heading = re.compile(ARTICLE_MARKER_PATTERNS["mada_bare_num"])
    rx_ruling = re.compile(ARTICLE_MARKER_PATTERNS["taan_ruling"])
    n_head = texts.map(lambda t: len(rx_heading.findall(t)))
    n_rule = texts.map(lambda t: len(rx_ruling.findall(t)))
    genre_mix = {
        "article_bearing": float((n_head >= 3).mean()),
        "ruling_bearing": float((n_rule >= 2).mean()),
        "both": float(((n_head >= 3) & (n_rule >= 2)).mean()),
        "neither": float(((n_head < 3) & (n_rule < 2)).mean()),
    }

    return CorpusProfile(
        n_docs=len(df),
        n_tokens=int(tokens.sum()),
        docs_with_newlines=int(texts.str.contains("\n").sum()),
        mean_chars=float(texts.str.len().mean()),
        genre_mix=genre_mix,
        token_stats={
            "min": int(tokens.min()),
            "p25": float(tokens.quantile(0.25)),
            "median": float(tokens.median()),
            "mean": float(tokens.mean()),
            "p75": float(tokens.quantile(0.75)),
            "p95": float(tokens.quantile(0.95)),
            "max": int(tokens.max()),
        },
        law_names=int(df["law_name"].nunique()),
        categories=Counter(c for cats in df["categories"] for c in cats),
        marker_doc_coverage=marker_coverage,
        marker_total_hits=marker_hits,
        empty_docs=empty,
        low_arabic_docs=low_arabic,
        duplicate_texts=int(texts.duplicated().sum()),
    )


def write_profile_report(profile: CorpusProfile, path: Path | None = None) -> Path:
    """Write the profile as markdown so it can be linked from the README."""
    path = path or (C.REPORTS_DIR / "data_profile.md")
    ts = profile.token_stats
    lines = [
        "# Corpus data-quality profile",
        "",
        f"Source: `{C.CORPUS_DATASET}`",
        "",
        "## Shape",
        "",
        f"- Documents: **{profile.n_docs:,}**",
        f"- Total tokens (dataset-reported, cl100k_base): **{profile.n_tokens:,}**",
        f"- Distinct `law_name` values: **{profile.law_names:,}**",
        f"- Exact-duplicate texts: **{profile.duplicate_texts}**",
        f"- Documents under 200 chars: **{len(profile.empty_docs)}**",
        f"- Mean characters per document: **{profile.mean_chars:,.0f}**",
        f"- Documents containing *any* newline character: "
        f"**{profile.docs_with_newlines}** of {profile.n_docs:,}",
        "",
        "That last row is not a typo. Every document is a single unbroken run of"
        " text with no line structure whatsoever, so nothing can be segmented by"
        " layout — all structure must be recovered from inline Arabic markers.",
        "",
        "## Genre mix",
        "",
        "| genre signal | % of docs |",
        "|---|---|",
        f"| carries ≥3 article headings (`مادة N`) | {profile.genre_mix['article_bearing']*100:.1f}% |",
        f"| carries ≥2 ruling citations (`الطعن رقم N لسنة Y`) | {profile.genre_mix['ruling_bearing']*100:.1f}% |",
        f"| both | {profile.genre_mix['both']*100:.1f}% |",
        f"| neither (unstructured prose) | {profile.genre_mix['neither']*100:.1f}% |",
        "",
        "The corpus is **two genres in one dataset**: codified statutes organised"
        " into numbered articles, and Court of Cassation rulings organised into"
        " numbered appeals. They need different segmentation rules, and a"
        " meaningful fraction of documents contain both.",
        "",
        "## Tokens per document",
        "",
        "| min | p25 | median | mean | p75 | p95 | max |",
        "|---|---|---|---|---|---|---|",
        f"| {ts['min']:,} | {ts['p25']:,.0f} | {ts['median']:,.0f} | "
        f"{ts['mean']:,.0f} | {ts['p75']:,.0f} | {ts['p95']:,.0f} | {ts['max']:,} |",
        "",
        "**This is the single most important number in the report.** A document is a"
        " whole law, not an article. Naive fixed-token chunking therefore cuts"
        " straight through article boundaries, which is exactly the unit a legal"
        " question asks about.",
        "",
        "## Structural marker coverage",
        "",
        "| marker | % of docs containing | total occurrences |",
        "|---|---|---|",
    ]
    for name in profile.marker_doc_coverage:
        lines.append(
            f"| `{name}` | {profile.marker_doc_coverage[name]*100:.1f}% | "
            f"{profile.marker_total_hits[name]:,} |"
        )
    lines += [
        "",
        "## Categories",
        "",
        "| category | documents |",
        "|---|---|",
    ]
    for cat, n in profile.categories.most_common(25):
        lines.append(f"| {cat} | {n} |")

    if profile.low_arabic_docs:
        lines += [
            "",
            "## Documents with <50% Arabic letters (sampled head)",
            "",
            ", ".join(f"`{d}`" for d in profile.low_arabic_docs[:20]),
        ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (C.REPORTS_DIR / "data_profile.json").write_text(
        json.dumps(profile.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def sample_marker_contexts(
    df: pd.DataFrame, pattern: str, n: int = 12, window: int = 90
) -> list[str]:
    """Return raw snippets around marker matches, for eyeballing."""
    rx = re.compile(pattern)
    out: list[str] = []
    for text in df["text"].head(200):
        for m in rx.finditer(text):
            start = max(0, m.start() - 10)
            out.append(normalize_light(text[start : m.end() + window]).replace("\n", " ⏎ "))
            if len(out) >= n:
                return out
    return out
