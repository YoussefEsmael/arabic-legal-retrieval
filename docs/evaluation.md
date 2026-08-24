# Evaluation

How correctness is defined, what was measured, and what the numbers can and cannot
support.

---

## Ground truth comes from upstream data, never from this project

**The rule: if gold labels came from my own chunker, a boundary drawn in the wrong
place would move the prediction *and* the target, and the recall number would mean
nothing.**

1. [`fr3on/eg-legal-instruction-following`](https://huggingface.co/datasets/fr3on/eg-legal-instruction-following)
   supplies, per row, metadata (`article_number`, `document_title`) and the
   **verbatim text of that article**.
2. That verbatim text is located inside
   [`dataflare/egypt-legal-corpus`](https://huggingface.co/datasets/dataflare/egypt-legal-corpus)
   by normalised substring search — **512 articles anchored, 92.6% success**.
3. The gold label is the located span, sampled into four **probe keys** spread
   through the article. A retrieved chunk counts as a hit if it contains any probe.

Probes rather than "does the chunk contain the article's first line", because chunk
boundaries fall in different places under different strategies — an opening-line
test would silently credit whichever strategy happens to start chunks where articles
start. Sampling throughout means a chunk covering the *middle* of the gold article
is recognised by both strategies, which is the only way the comparison stays fair.

The seed dataset is **not** used as questions: its `instruction` field is one of four
fixed templates and its `output` mechanically restates the input. It is a source of
verified article text, nothing more.

### Controlling question-generation bias

Questions are drafted by a local Qwen2.5 from anchored articles, which risks the
classic leak: an LLM shown a passage writes a question inheriting its rare
vocabulary, so retrieval then succeeds by string matching and reported recall is
inflated.

Two countermeasures: the drafting prompt forbids quoting, and every draft is scored
for **lexical leakage** — longest run of shared content words, plus token overlap —
with over-threshold drafts rejected. Of 34 curated drafts, 33 were accepted and 1
rejected (6-word verbatim run, 0.72 overlap). Median overlap among accepted
questions: **0.26**. The 164 domain questions were additionally checked for
question–article correspondence, and 8 were dropped for drifting from their source
([`reports/correspondence_check.md`](../reports/correspondence_check.md)).

That number is disclosed rather than hidden, because it is the main reason to
distrust this eval set.

---

## The four eval sets

The distinction is stated whenever a number is quoted.

| file | n | what it is |
|---|---|---|
| `eval_set_current.jsonl` | **197** answerable (+8 oos, +4 routing) | gold points at the edition **in force**. Used for every headline claim. MDE ~9.9 pp |
| `eval_set_full.jsonl` | same qids | the **original** gold editions, retained so the labelling correction stays a paired, reproducible comparison rather than an overwrite |
| `eval_set.jsonl` | 33 curated | the original criminal-law questions. MDE ~24 pp. Superseded for headline use |
| `eval_set_lookup_large.jsonl` | 398 | template-generated lookups, no LLM involved, self-verified at 100% precision against corpus headings. Used for A/B decisions between interchangeable components. MDE ~7 pp |
| `out_of_scope.jsonl` | 34 | verified adversarial negatives, used with the original 8 to calibrate the gate |

Because the first two share identical qids and differ *only* in gold, **every run
records a fingerprint of the ground truth** (doc ids, article numbers, probes)
alongside its metrics, and `10_significance.py` refuses to pair runs whose
fingerprints differ — or runs predating the field, rather than grandfathering them.
Without this, a paired test across the two would have silently blended two
definitions of correct.

This guard is not decorative, and it caught something real. `improved_namaa.json` —
a full pipeline run under the rejected Arabic reranker — predated the fingerprint
field and was therefore *unpairable*: it shared qids with the current set, so
nothing else would have flagged it.

It also exposed a gap in the guard itself. `10_significance.py` applied the check;
`09_failure_analysis.py` did not, and its "another configuration ranks this first"
tables were quietly comparing the shipped run against that unverifiable one. Adding
the same check to `09` changed the count of rank-1 losses. **A guard is only worth
the number of places that apply it**, which is an argument for putting it in one
shared helper rather than trusting two scripts to agree.

The run itself is retired rather than kept: the Namaa-vs-v2-m3 comparison it was
supposed to support is measured far better in
[`reports/reranker_comparison_curated.md`](../reports/reranker_comparison_curated.md),
where both models re-score an **identical cached candidate pool** so the
cross-encoder is the only variable. A whole separate pipeline run on unrecorded
ground truth is weaker evidence for the same claim, and a trap for anything that
loads `results/*.json`.

---

## Metrics

`recall@k`, `MRR@10`, `nDCG@10`, and two that exist for specific reasons:

**`article coverage@k`** — what fraction of the *whole* gold provision was retrieved,
rather than whether a fragment matched. This is the metric that isolates chunking.

**`recall@budget`** — because `recall@k` structurally favours whichever strategy
makes **bigger chunks**. A 512-token window is ~2.5× an article chunk, so at k=5 the
baseline is handed ~2,560 tokens of context while the article strategy gets ~1,000.
A larger net catches more fish; that says nothing about whether it is aimed better.

What constrains the deployed system is the LLM's context window, measured in tokens.
So `recall@budget` fills both systems' results up to an **identical token budget**
and asks which one puts the answer inside it:

| | baseline | shipped |
|---|---|---|
| mean tokens to reach the answer | 1,450 | **278** |
| answer inside a 1,024-token budget | 47.7% | **91.4%** |

This metric exists specifically because quoting only `recall@k` would have been a
rigged experiment in the pipeline's own favour.

---

## Significance

10,000 bootstrap resamples, paired on question, 95% percentile intervals
([`evaluation/significance.py`](../src/arabic_legal_rag/evaluation/significance.py)).
Paired because shared question difficulty cancels, which is where the power comes
from; comparing two independent intervals for overlap would be a much weaker test.

**Minimum detectable effect at n=197: ~9.9 pp.** Any difference smaller than that is
indistinguishable from resampling noise, whatever the point estimate says.

The verdict vocabulary is four-valued on purpose — `significant`, `significantly
worse`, `suggestive`, `not established`. An earlier version tested only "is B better
than A?", so a **significant regression** came back as "not established", which reads
as "no difference". That is how a bad change ships. Five of six metrics in one
comparison were mislabelled that way before it was fixed.

### What survived and what did not

| change | recall@1 | verdict |
|---|---|---|
| article chunking | 0.376 → 0.452 | significant |
| + hybrid retrieval | → 0.487 | significant |
| + `bge-reranker-v2-m3` reordering | → 0.736 | significant |
| + deterministic priors | → **0.782** | significant (+4.6 pp, p=0.006) |
| contextual chunk enrichment | 0.782 → 0.782 | **not established on any metric** |
| multi-query expansion | → 0.761 | **significantly worse** on recall@1 |
| HyDE | → 0.756 | **significantly worse** on 4 of 6 metrics |
| `GATE-AraBert-v1` embedder | 0.650 → 0.604 | **significantly worse** on 3 of 6 |
| `Namaa-ARA-Reranker-V1` | 0.736 → 0.650 | **significantly worse** (−8.6 pp) |

Four ideas were built, measured and rejected. Details in [findings.md](findings.md).

---

## Answer quality

Measured on the shipped pipeline over all 197 answerable questions
([`results/generation_summary.json`](../results/generation_summary.json)):

| | value |
|---|---|
| mean faithfulness | **0.845** |
| median | **1.00** |
| answers fully grounded | **56.1%** |
| refused by the gate | 0 / 197 |
| judged | 196 / 197 *(one answer failed to parse)* |
| mean end-to-end latency | 42.6s *(7B generator **and** 7B judge, eval path)* |

**The judge is the same model that writes the answers.** Qwen2.5-7B judging its own
family shares its blind spots, and the $0/6GB constraint rules out a larger
independent judge. Rather than only disclosing that, it was measured
([`reports/judge_validation.md`](../reports/judge_validation.md)) by manufacturing
answers whose faithfulness is known by construction — 24 cases, each a verbatim-copied
answer with one meaning-changing corruption applied:

| corruption | caught |
|---|---|
| negation inserted | 100% |
| actor swapped | 100% |
| number altered | **50%** |
| unsupported sentence appended | 50% |

Overall 75% detection, 16.7% false-flag rate. **The judge is weakest at altered
numbers** — which in legal text are sentence lengths, fine amounts and filing
deadlines, the single most consequential error class.

So 0.845 is not a good number. Roughly one claim in six is unsupported by the text
the model was given, only 56% of answers are fully grounded, and the miss rate on
numbers means numeric claims specifically are worse than that. **This, not
retrieval, is the weakest link in the system.**

---

## Limitations

Stated plainly, because a README that claims more than its eval supports is worse
than one that claims less.

**The eval set covers 19 laws across 8 domains, not 1,997 laws.** Retrieval runs
against all 2,434 documents throughout, so the haystack was always full-size; it is
the *needles* that are clustered. Maritime and administrative law remain untested.

**197 questions resolve effects down to ~10 pp.** Measured, not estimated. A 5 pp
gain would be invisible. Confidence intervals on the per-domain rows are much wider
than the aggregate — 19–33 questions each — so treat the domain ranking as
direction, not measurement.

**Half the eval questions are LLM-drafted.** Filtered for leakage and checked for
correspondence, but the *questions* still carry a model's idea of how a person would
ask, which is not how people actually ask. A hand-written eval set by a lawyer would
be strictly better.

**Specificity rests on 42 negatives, all written by one person.** Better than the 8
it started with — that expansion overturned a false 100% — but a guardrail validated
only against negatives its own author imagined is validated against a limited
imagination.

**The priors' increment is partly labelling-dependent.** The `edition_currency` prior
and the edition-corrected gold labels encode the **same judgement** ("prefer the text
in force"), so part of the +4.6 pp is agreement with a policy I chose. The correction
is defensible independently — citing repealed law is wrong, and it was documented
before the priors existed — but I would not quote +4.6 pp without this sentence
attached.

**Edition currency is measurable on one law family.** Only `قانون المرافعات` carries
explicit amendment markers, so the currency metric is computed over **16 questions**.
Direction is solid; the rate is not.

**recall@1 is 0.782 against a 0.80 target, and the gap is inside the noise.** 154 of
197 rank first; 158 would clear 0.80. At an MDE of ~9.9 pp, "0.782 vs 0.800" is not a
distinction this eval set can resolve. Closing it by tuning the prior weights against
these same 197 questions would be circular.

**The corpus itself contains noise.** Some documents carry OCR-style artefacts — one
retrieved chunk begins `من 5 دودو 5 امر خروج نهائي مجموعة جاجا`. That is upstream
data quality, not a pipeline bug, but it caps achievable precision. 349 documents are
exact duplicates, handled by retrieval-time deduplication.
