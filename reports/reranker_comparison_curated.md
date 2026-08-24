# Reranker comparison — curated slice

Slice: **197 questions** (`eval_set_full.jsonl`). Every model re-scores an identical cached candidate pool, so the cross-encoder is the only variable.

The `none` arm is RRF ordering with no cross-encoder. It is the bar that matters: the incumbent `bge-reranker-base` *loses* to it on the curated set, so a replacement has to beat plain fusion, not just beat the incumbent.

## Results

| model | recall@1 | recall@5 | MRR@10 | ms/query |
|---|---|---|---|---|
| `none` | 0.492 | 0.812 | 0.626 | 0 |
| `Namaa-ARA-Reranker-V1` | 0.650 | 0.924 | 0.765 | 3867 |
| `bge-reranker-v2-m3` | 0.736 | 0.924 | 0.814 | 4205 |

## Paired bootstrap vs no-reranker control

| model | metric | delta | 95% CI | p | verdict |
|---|---|---|---|---|---|
| `Namaa-ARA-Reranker-V1` | recall@1 | +15.7 pp | [+8.6, +22.8] | 0.000 | significant |
| `Namaa-ARA-Reranker-V1` | recall@5 | +11.2 pp | [+6.6, +15.7] | 0.000 | significant |
| `Namaa-ARA-Reranker-V1` | recall@10 | +7.1 pp | [+3.6, +10.7] | 0.000 | significant |
| `Namaa-ARA-Reranker-V1` | MRR@10 | +13.9 pp | [+8.9, +18.9] | 0.000 | significant |
| `bge-reranker-v2-m3` | recall@1 | +24.4 pp | [+17.8, +31.5] | 0.000 | significant |
| `bge-reranker-v2-m3` | recall@5 | +11.2 pp | [+6.6, +16.2] | 0.000 | significant |
| `bge-reranker-v2-m3` | recall@10 | +6.6 pp | [+3.6, +10.2] | 0.000 | significant |
| `bge-reranker-v2-m3` | MRR@10 | +18.8 pp | [+14.1, +23.5] | 0.000 | significant |

## Point estimates with intervals

| model | recall@1 |
|---|---|
| `none` | 49.2% [42.1, 56.3] |
| `Namaa-ARA-Reranker-V1` | 65.0% [58.4, 71.6] |
| `bge-reranker-v2-m3` | 73.6% [67.5, 79.7] |
