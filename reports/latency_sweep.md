# Reranker pool size — quality vs latency

Slice: **197 questions** (`eval_set_current.jsonl`), reranker `BAAI/bge-reranker-v2-m3` on cuda.

Retrieval runs once at the maximum pool size and each arm re-scores a prefix of the identical candidate list, so pool size is the only variable.

| candidates | recall@1 | recall@5 | MRR@10 | ms/query | speedup |
|---|---|---|---|---|---|
| 30 | 0.736 | 0.924 | 0.813 | 3310 | 1.0x |
| 20 | 0.731 | 0.909 | 0.802 | 2809 | 1.2x |
| 15 | 0.726 | 0.898 | 0.797 | 2033 | 1.6x |
| 10 | 0.706 | 0.868 | 0.776 | 1477 | 2.2x |
| 5 | 0.675 | 0.812 | 0.736 | 573 | 5.8x |

## Cost of shrinking the pool (paired vs 30 candidates)

| candidates | recall@1 delta | 95% CI | verdict |
|---|---|---|---|
| 20 | -0.5 pp | [-2.5, +1.0] | no detectable difference |
| 15 | -1.0 pp | [-3.0, +1.0] | no detectable difference |
| 10 | -3.0 pp | [-6.1, -0.5] | **detectable loss** |
| 5 | -6.1 pp | [-10.7, -2.0] | **detectable loss** |

## Point estimates

| candidates | recall@1 |
|---|---|
| 30 | 73.6% [67.5, 79.7] |
| 20 | 73.1% [67.0, 79.2] |
| 15 | 72.6% [66.5, 78.7] |
| 10 | 70.6% [64.0, 76.6] |
| 5 | 67.5% [60.9, 74.1] |
