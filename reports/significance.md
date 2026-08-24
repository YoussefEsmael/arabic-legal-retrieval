# Error bars — is the improvement real?

Eval set: **197 answerable questions**. 10,000 bootstrap resamples, 95% percentile intervals.

**Minimum detectable effect at this sample size: ~10 pp.** Any reported difference smaller than that is indistinguishable from resampling noise, whatever the point estimate says.

## Metrics with confidence intervals

| metric | `baseline` | `improved_priors` |
|---|---|---|
| recall@1 | 37.6% [31.0, 44.2] | 78.2% [72.1, 83.8] |
| recall@3 | 57.4% [50.3, 64.5] | 88.3% [83.8, 92.9] |
| recall@5 | 65.5% [58.9, 72.1] | 91.9% [87.8, 95.4] |
| recall@10 | 78.7% [72.6, 84.3] | 93.9% [90.4, 97.0] |
| MRR@10 | 49.4% [43.6, 55.2] | 83.8% [79.2, 88.2] |
| coverage | 70.3% [64.5, 76.1] | 91.1% [87.6, 94.4] |

## Paired comparison — `improved_priors` vs `baseline`

Paired on the same questions: shared difficulty cancels, which is where the statistical power comes from. Comparing two independent intervals for overlap would be the wrong test and much weaker.

| metric | delta | 95% CI | p | `improved_priors` wins / `baseline` wins | verdict |
|---|---|---|---|---|---|
| recall@1 | +40.6 pp | [+32.0, +49.2] | 0.000 | 92 / 12 | **significant** |
| recall@3 | +31.0 pp | [+23.4, +38.6] | 0.000 | 68 / 7 | **significant** |
| recall@5 | +26.4 pp | [+19.8, +33.0] | 0.000 | 56 / 4 | **significant** |
| recall@10 | +15.2 pp | [+9.6, +20.8] | 0.000 | 33 / 3 | **significant** |
| MRR@10 | +34.4 pp | [+27.8, +41.2] | 0.000 | 105 / 21 | **significant** |
| coverage | +20.8 pp | [+15.0, +26.6] | 0.000 | 60 / 5 | **significant** |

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
| `improved_multiquery` | 81.8% [70.5, 93.2] | 74.5% [67.3, 81.0] |
| **`improved_priors`** | 86.4% [75.0, 95.5] | 75.8% [68.6, 82.4] |
| `improved_score_only` | 52.3% [36.4, 65.9] | 47.7% [39.9, 55.6] |

## What this means

- **Significant** (two-sided 95% interval clears zero): recall@1, recall@3, recall@5, recall@10, MRR@10, coverage. `improved_priors` is better than `baseline` on these by more than resampling noise explains.

- **The eval set, not the retriever, is what limits the next step.** At n=197 this suite resolves differences of roughly 10 pp. Anything smaller than that cannot be measured here, so a change projected below the threshold should not be evaluated against this set at all — expand the set first.

- **`improved_priors` is the better configuration on this eval set**, significant on 6 of 6 metrics with no significant regression.
