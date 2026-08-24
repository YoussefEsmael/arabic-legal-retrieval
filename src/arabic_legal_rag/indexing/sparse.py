"""BM25 over Arabic-normalised tokens, backed by a sparse weight matrix.

``rank_bm25`` is in the environment and would work, but its ``get_scores`` walks
a Python list of per-document dicts once per query term — O(n_docs) interpreted
work for every term, on every query. With 42k chunks and an eval loop that
issues thousands of queries across configuration sweeps, that becomes the
bottleneck.

The observation that avoids it: the BM25 weight of term *t* in document *d*

    w(d,t) = idf(t) · f(d,t)·(k1+1) / (f(d,t) + k1·(1 − b + b·|d|/avgdl))

depends only on the corpus, never on the query. So it can be computed once at
build time and stored as a sparse matrix; scoring a query then reduces to
summing a handful of columns. Queries drop to sub-millisecond and the index is
a single ~50MB file.

Why BM25 is in this system at all: legal questions are full of exact tokens —
article numbers, law numbers, years ("قانون رقم 25 لسنة 1920"). Dense embeddings
are famously weak at exactly this, and it is the query class where a legal
assistant most needs to be right.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ..arabic import tokenize

K1 = 1.5
B = 0.75


#: How surface forms are collapsed before indexing. Chosen by measurement, not
#: assumption — see ``reports/morphology_ablation.md``. On 398 questions with
#: BM25 evaluated alone, CAMeL lemmatisation beat the previous prefix-only
#: default by **+13.8 pp recall@1** (95% CI [+10.6, +17.3]) while also running
#: ~30% faster, because collapsing 83k surface forms to 26k lemmas leaves fewer
#: columns to sum per query.
DEFAULT_MORPH_MODE = "lemma"


@dataclass
class BM25Index:
    """Column-sliceable BM25. ``weights`` is CSC ``(n_docs, n_terms)``."""

    weights: sp.csc_matrix
    vocab: dict[str, int]
    chunk_ids: list[str]
    k1: float = K1
    b: float = B
    #: Must match the mode the index was built with — a query tokenised
    #: differently from the corpus simply misses. Persisted alongside the
    #: weights so a stale index cannot be silently queried the wrong way.
    morph_mode: str = DEFAULT_MORPH_MODE

    @property
    def n_docs(self) -> int:
        return self.weights.shape[0]

    def score(self, query: str) -> np.ndarray:
        """BM25 scores for every document. Unseen query terms contribute 0."""
        cols = [
            self.vocab[t]
            for t in tokenize(query, mode=self.morph_mode)
            if t in self.vocab
        ]
        if not cols:
            return np.zeros(self.n_docs, dtype=np.float32)
        # Duplicated query terms legitimately count twice (BM25 with a flat
        # query-term-frequency component), so no de-duplication here.
        sub = self.weights[:, cols]
        return np.asarray(sub.sum(axis=1)).ravel().astype(np.float32)

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        scores = self.score(query)
        if k >= len(scores):
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, k)[:k]
            idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / "bm25_weights.npz", self.weights.tocsr())
        (directory / "bm25_vocab.json").write_text(
            json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8"
        )
        (directory / "bm25_meta.json").write_text(
            json.dumps({
                "k1": self.k1,
                "b": self.b,
                "n_docs": self.n_docs,
                "morph_mode": self.morph_mode,
            }),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path, chunk_ids: list[str]) -> "BM25Index":
        weights = sp.load_npz(directory / "bm25_weights.npz").tocsc()
        vocab = json.loads((directory / "bm25_vocab.json").read_text(encoding="utf-8"))
        meta = json.loads((directory / "bm25_meta.json").read_text(encoding="utf-8"))
        return cls(
            weights=weights,
            vocab=vocab,
            chunk_ids=chunk_ids,
            k1=meta["k1"],
            b=meta["b"],
            # Indexes built before the morphology ablation carry no mode; they
            # were prefix-stripped, so default to that rather than to the new
            # global default, which would mis-tokenise every query against them.
            morph_mode=meta.get("morph_mode", "prefix"),
        )


def build_bm25(
    texts: list[str],
    chunk_ids: list[str],
    k1: float = K1,
    b: float = B,
    min_df: int = 1,
    morph_mode: str = DEFAULT_MORPH_MODE,
) -> BM25Index:
    """Tokenise, build the term-document matrix, bake BM25 weights into it."""
    tokenized = [tokenize(t, mode=morph_mode) for t in texts]

    vocab: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[int] = []
    doc_len = np.zeros(len(tokenized), dtype=np.float32)

    for d, tokens in enumerate(tokenized):
        doc_len[d] = len(tokens)
        counts: dict[int, int] = {}
        for tok in tokens:
            col = vocab.get(tok)
            if col is None:
                col = len(vocab)
                vocab[tok] = col
            counts[col] = counts.get(col, 0) + 1
        rows.extend([d] * len(counts))
        cols.extend(counts.keys())
        vals.extend(counts.values())

    tf = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(len(tokenized), len(vocab)),
    )

    if min_df > 1:
        df_all = np.diff(tf.tocsc().indptr)
        keep = np.flatnonzero(df_all >= min_df)
        tf = tf.tocsc()[:, keep].tocsr()
        remap = {old: new for new, old in enumerate(keep)}
        vocab = {t: remap[c] for t, c in vocab.items() if c in remap}

    n_docs = tf.shape[0]
    df = np.diff(tf.tocsc().indptr).astype(np.float32)
    # Robertson/Sparck-Jones idf with the +1 that keeps it non-negative.
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

    avgdl = float(doc_len.mean()) if n_docs else 1.0
    # Per-row length normaliser: k1·(1 − b + b·|d|/avgdl)
    norm = (k1 * (1.0 - b + b * doc_len / max(avgdl, 1e-6))).astype(np.float32)

    coo = tf.tocoo()
    f = coo.data
    weights_data = idf[coo.col] * (f * (k1 + 1.0)) / (f + norm[coo.row])
    weights = sp.csr_matrix(
        (weights_data.astype(np.float32), (coo.row, coo.col)), shape=tf.shape
    ).tocsc()

    return BM25Index(
        weights=weights, vocab=vocab, chunk_ids=chunk_ids,
        k1=k1, b=b, morph_mode=morph_mode,
    )
