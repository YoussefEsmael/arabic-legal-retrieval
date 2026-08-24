# Error bars — is the improvement real?

Eval set: **197 answerable questions**. 10,000 bootstrap resamples, 95% percentile intervals.

**Minimum detectable effect at this sample size: ~10 pp.** Any reported difference smaller than that is indistinguishable from resampling noise, whatever the point estimate says.

## Metrics with confidence intervals

| metric | `improved` | `improved_contextual` |
|---|---|---|
| recall@1 | 73.6% [67.5, 79.7] | 73.6% [67.5, 79.7] |
| recall@3 | 88.8% [84.3, 92.9] | 87.8% [83.2, 91.9] |
| recall@5 | 92.4% [88.3, 95.9] | 89.8% [85.3, 93.9] |
| recall@10 | 93.9% [90.4, 97.0] | 92.4% [88.3, 95.9] |
| MRR@10 | 81.3% [76.6, 85.8] | 80.7% [75.8, 85.3] |
| coverage | 91.5% [87.9, 94.8] | 90.1% [86.2, 93.7] |

## Paired comparison — `improved_contextual` vs `improved`

Paired on the same questions: shared difficulty cancels, which is where the statistical power comes from. Comparing two independent intervals for overlap would be the wrong test and much weaker.

| metric | delta | 95% CI | p | `improved_contextual` wins / `improved` wins | verdict |
|---|---|---|---|---|---|
| recall@1 | +0.0 pp | [-3.6, +3.6] | 0.558 | 6 / 6 | not established |
| recall@3 | -1.0 pp | [-4.6, +2.5] | 0.763 | 5 / 7 | not established |
| recall@5 | -2.5 pp | [-5.6, +0.5] | 0.974 | 2 / 7 | not established |
| recall@10 | -1.5 pp | [-3.6, +0.5] | 0.955 | 1 / 4 | not established |
| MRR@10 | -0.6 pp | [-3.2, +1.9] | 0.677 | 11 / 15 | not established |
| coverage | -1.4 pp | [-3.6, +0.5] | 0.929 | 1 / 4 | not established |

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
| **`improved_contextual`** | 75.0% [61.4, 86.4] | 73.2% [66.0, 79.7] |
| `improved_gate` | 77.3% [63.6, 88.6] | 66.7% [58.8, 73.9] |
| `improved_hyde` | 86.4% [75.0, 95.5] | 72.5% [65.4, 79.7] |
| `improved_multiquery` | 81.8% [70.5, 93.2] | 74.5% [67.3, 81.0] |
| `improved_priors` | 86.4% [75.0, 95.5] | 75.8% [68.6, 82.4] |
| `improved_score_only` | 52.3% [36.4, 65.9] | 47.7% [39.9, 55.6] |

## What this means

- **Not established**: recall@1, recall@3, recall@5, recall@10, MRR@10, coverage. The observed difference is within what resampling 197 questions can produce by chance. That is not evidence of equivalence — it is absence of evidence either way.

- **The eval set, not the retriever, is what limits the next step.** At n=197 this suite resolves differences of roughly 10 pp. Anything smaller than that cannot be measured here, so a change projected below the threshold should not be evaluated against this set at all — expand the set first.

- **No metric supports shipping `improved_contextual` over `improved`.** Every difference is either a regression or inside the noise floor.
