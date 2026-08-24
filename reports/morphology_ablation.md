# Morphological collapsing — does it help Arabic legal retrieval?

Slice: **398 questions** (`eval_set_lookup_large.jsonl`), BM25 evaluated **alone** over identical chunks so tokenisation is the only variable. Measured on the large slice because its ~7 pp minimum detectable effect can resolve tokeniser differences that the 33-question curated set (~24 pp) cannot.

| mode | recall@1 | recall@5 | recall@10 | MRR@10 | vocabulary | ms/query |
|---|---|---|---|---|---|---|
| `none` | 0.259 | 0.422 | 0.467 | 0.326 | 83,000 | 4.4 |
| **`prefix`** | 0.334 | 0.462 | 0.508 | 0.390 | 52,530 | 4.2 |
| `root` | 0.342 | 0.482 | 0.528 | 0.401 | 41,867 | 4.2 |
| `lemma` | 0.472 | 0.560 | 0.621 | 0.506 | 25,656 | 2.9 |

## Paired comparison against the incumbent (`prefix`)

| mode | recall@1 delta | 95% CI | verdict |
|---|---|---|---|
| `none` | -7.5 pp | [-10.3, -4.8] | **worse** |
| `root` | +0.8 pp | [-1.3, +2.8] | no detectable difference |
| `lemma` | +13.8 pp | [+10.6, +17.3] | **better** |

## Point estimates with intervals

| mode | recall@1 |
|---|---|
| `none` | 25.9% [21.6, 30.2] |
| `prefix` | 33.4% [28.6, 38.2] |
| `root` | 34.2% [29.6, 38.9] |
| `lemma` | 47.2% [42.2, 52.0] |
