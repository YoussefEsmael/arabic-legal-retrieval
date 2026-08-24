# Error bars — is the improvement real?

Eval set: **197 answerable questions**. 10,000 bootstrap resamples, 95% percentile intervals.

**Minimum detectable effect at this sample size: ~10 pp.** Any reported difference smaller than that is indistinguishable from resampling noise, whatever the point estimate says.

## Metrics with confidence intervals

| metric | `improved_priors` | `improved_multiquery` |
|---|---|---|
| recall@1 | 78.2% [72.1, 83.8] | 76.1% [70.1, 82.2] |
| recall@3 | 88.3% [83.8, 92.9] | 88.8% [84.3, 92.9] |
| recall@5 | 91.9% [87.8, 95.4] | 91.4% [87.3, 94.9] |
| recall@10 | 93.9% [90.4, 97.0] | 93.4% [89.8, 96.4] |
| MRR@10 | 83.8% [79.2, 88.2] | 82.7% [78.0, 87.1] |
| coverage | 91.1% [87.6, 94.4] | 90.6% [86.8, 94.0] |

## Paired comparison — `improved_multiquery` vs `improved_priors`

Paired on the same questions: shared difficulty cancels, which is where the statistical power comes from. Comparing two independent intervals for overlap would be the wrong test and much weaker.

| metric | delta | 95% CI | p | `improved_multiquery` wins / `improved_priors` wins | verdict |
|---|---|---|---|---|---|
| recall@1 | -2.0 pp | [-4.1, -0.5] | 1.000 | 0 / 4 | significantly worse |
| recall@3 | +0.5 pp | [-1.5, +3.0] | 0.421 | 3 / 2 | not established |
| recall@5 | -0.5 pp | [-2.5, +1.0] | 0.818 | 1 / 2 | not established |
| recall@10 | -0.5 pp | [-2.0, +1.0] | 0.820 | 1 / 2 | not established |
| MRR@10 | -1.1 pp | [-3.0, +0.4] | 0.914 | 4 / 6 | not established |
| coverage | -0.5 pp | [-2.0, +1.0] | 0.820 | 1 / 2 | not established |

## Stratified: article lookups vs natural questions

44 lookup and 153 natural questions. Reported separately because the aggregate was shown to average two opposite effects (see `failure_analysis.md`). Intervals on these subsets are wide — treat them as direction, not measurement.

| configuration | lookup recall@1 | natural recall@1 |
|---|---|---|
| `ablation_article_chunk_only` | 22.7% [11.4, 36.4] | 51.6% [43.8, 59.5] |
| `ablation_article_hybrid_norerank` | 52.3% [36.4, 65.9] | 47.7% [39.9, 55.6] |
| `ablation_bm25_only` | 47.7% [34.1, 61.4] | 36.6% [29.4, 44.4] |
| `ablation_hybrid_only` | 38.6% [25.0, 52.3] | 46.4% [38.6, 54.2] |
| `baseline` | 11.4% [2.3, 22.7] | 45.1% [37.3, 52.9] |
| `demo` | 86.4% [75.0, 95.5] | 73.9% [66.7, 80.4] |
| `improved` | 75.0% [61.4, 86.4] | 73.2% [66.0, 80.4] |
| `improved_contextual` | 75.0% [61.4, 86.4] | 73.2% [66.0, 79.7] |
| `improved_gate` | 77.3% [63.6, 88.6] | 66.7% [58.8, 73.9] |
| `improved_hyde` | 86.4% [75.0, 95.5] | 72.5% [65.4, 79.7] |
| **`improved_multiquery`** | 81.8% [70.5, 93.2] | 74.5% [67.3, 81.0] |
| `improved_priors` | 86.4% [75.0, 95.5] | 75.8% [68.6, 82.4] |
| `improved_score_only` | 52.3% [36.4, 65.9] | 47.7% [39.9, 55.6] |

## What this means

- **Significantly worse**: recall@1. `improved_multiquery` *loses* to `improved_priors` on these, and the interval clears zero in the negative direction. This is a distinct verdict from "not established" on purpose — a regression that reads as "no difference" is how a bad change ships.
- **Not established**: recall@3, recall@5, recall@10, MRR@10, coverage. The observed difference is within what resampling 197 questions can produce by chance. That is not evidence of equivalence — it is absence of evidence either way.

- **The eval set, not the retriever, is what limits the next step.** At n=197 this suite resolves differences of roughly 10 pp. Anything smaller than that cannot be measured here, so a change projected below the threshold should not be evaluated against this set at all — expand the set first.

- **No metric supports shipping `improved_multiquery` over `improved_priors`.** Every difference is either a regression or inside the noise floor.
