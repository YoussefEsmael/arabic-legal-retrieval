"""Reciprocal rank fusion of the dense and sparse arms.

RRF rather than a weighted score sum, because the two arms produce scores on
incomparable scales: FAISS inner products are cosine similarities bounded in
[-1, 1] and clustered tightly around 0.5-0.8 for this corpus, while BM25 scores
are unbounded sums that ranged from 0 to ~21 in the smoke test and shift with
query length. Normalising them onto a common scale means choosing a
normalisation, and min-max over a top-k slice is notoriously unstable — one
outlier in the candidate list rewrites every other score.

RRF sidesteps the problem by discarding magnitudes and fusing *ranks*, which are
directly comparable by construction. The cost is that a run-away confident hit
in one arm gets no extra credit; the benefit is that the fusion has one
parameter (``k``) instead of a per-arm weight schedule that would need its own
tuning budget — and with 40 eval questions there is no budget to tune on
without overfitting.
"""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[int, float]]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float, dict[str, int]]]:
    """Fuse ranked lists.

    Args:
        ranked_lists: arm name -> ``[(doc_position, score), ...]``, best first.
        k: RRF smoothing constant. Larger ``k`` flattens the contribution
            difference between rank 1 and rank 10, making fusion more
            forgiving of one arm being confidently wrong.
        weights: optional per-arm multiplier, default 1.0 each.

    Returns:
        ``[(doc_position, fused_score, {arm: rank}), ...]`` sorted best first.
        The per-arm rank map is carried through deliberately — it is what makes
        a retrieval result explainable ("BM25 ranked this 1st, dense 34th"),
        which the agent trace surfaces to the user.
    """
    weights = weights or {}
    fused: dict[int, float] = defaultdict(float)
    ranks: dict[int, dict[str, int]] = defaultdict(dict)

    for arm, results in ranked_lists.items():
        w = weights.get(arm, 1.0)
        for rank, (pos, _score) in enumerate(results, start=1):
            fused[pos] += w / (k + rank)
            ranks[pos][arm] = rank

    return sorted(
        ((pos, score, ranks[pos]) for pos, score in fused.items()),
        key=lambda t: -t[1],
    )
