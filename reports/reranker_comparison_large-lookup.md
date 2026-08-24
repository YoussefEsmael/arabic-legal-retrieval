# Reranker comparison — large-lookup slice

Slice: **398 questions** (`eval_set_lookup_large.jsonl`). Every model re-scores an identical cached candidate pool, so the cross-encoder is the only variable.

The `none` arm is RRF ordering with no cross-encoder. It is the bar that matters: the incumbent `bge-reranker-base` *loses* to it on the curated set, so a replacement has to beat plain fusion, not just beat the incumbent.

## Results

| model | recall@1 | recall@5 | MRR@10 | ms/query |
|---|---|---|---|---|
| `none` | 0.319 | 0.603 | 0.426 | 0 |
| `bge-reranker-base` | 0.379 | 0.764 | 0.538 | 1235 |
| `Mizan-Rerank-v1` | 0.284 | 0.613 | 0.424 | 4220 |
| `Namaa-ARA-Reranker-V1` | 0.555 | 0.796 | 0.655 | 4871 |

## Paired bootstrap vs no-reranker control

| model | metric | delta | 95% CI | p | verdict |
|---|---|---|---|---|---|
| `bge-reranker-base` | recall@1 | +6.0 pp | [+0.0, +12.1] | 0.028 | suggestive |
| `bge-reranker-base` | recall@5 | +16.1 pp | [+11.8, +20.4] | 0.000 | significant |
| `bge-reranker-base` | recall@10 | +11.1 pp | [+8.0, +14.3] | 0.000 | significant |
| `bge-reranker-base` | MRR@10 | +11.2 pp | [+6.7, +15.6] | 0.000 | significant |
| `Mizan-Rerank-v1` | recall@1 | -3.5 pp | [-8.8, +1.8] | 0.914 | not established |
| `Mizan-Rerank-v1` | recall@5 | +1.0 pp | [-3.5, +5.5] | 0.346 | not established |
| `Mizan-Rerank-v1` | recall@10 | +7.8 pp | [+4.5, +11.1] | 0.000 | significant |
| `Mizan-Rerank-v1` | MRR@10 | -0.3 pp | [-4.0, +3.5] | 0.557 | not established |
| `Namaa-ARA-Reranker-V1` | recall@1 | +23.6 pp | [+17.3, +29.9] | 0.000 | significant |
| `Namaa-ARA-Reranker-V1` | recall@5 | +19.3 pp | [+15.3, +23.4] | 0.000 | significant |
| `Namaa-ARA-Reranker-V1` | recall@10 | +10.8 pp | [+7.8, +14.1] | 0.000 | significant |
| `Namaa-ARA-Reranker-V1` | MRR@10 | +22.8 pp | [+18.2, +27.4] | 0.000 | significant |

## Point estimates with intervals

| model | recall@1 |
|---|---|
| `none` | 31.9% [27.4, 36.4] |
| `bge-reranker-base` | 37.9% [33.2, 42.7] |
| `Mizan-Rerank-v1` | 28.4% [23.9, 32.9] |
| `Namaa-ARA-Reranker-V1` | 55.5% [50.8, 60.3] |
