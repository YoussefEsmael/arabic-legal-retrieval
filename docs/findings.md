# Findings

Results that were not what I expected, including the ones that cost me a claim I had
already published.

## The guardrail was 61.9% specific, not 100%

The confidence gate originally reported **100% sensitivity and 100% specificity** at a
threshold of -3.866, calibrated on 197 answerable and **8** hand-written out-of-scope
questions. That number went into the README.

Eight negatives cannot validate a guardrail. So
[`scripts/26_build_adversarial_negatives.py`](../scripts/26_build_adversarial_negatives.py)
builds 40 harder ones across eight attack types: absent domains, foreign jurisdictions,
invented statutes, future law, requests for advice instead of text, and questions about
the assistant itself.

**Every candidate is verified rather than trusted.** Hand-written negatives fail in the
direction that flatters the system, so each candidate gets retrieved for and is kept only
if its top score falls below the 5th percentile of answerable questions. Six were
rejected because the corpus can evidently answer them. One of those was a question about
compound interest, which retrieves a court ruling about compound interest. 34 survived.

Against 42 negatives instead of 8:

| | at -3.866 (published) | at -0.417 (recalibrated) |
|---|---|---|
| sensitivity | 100% | 95.4% |
| specificity | **61.9%** | 100% |

**16 of 42 out-of-scope questions would have been answered confidently.** The
distributions explain why. The 8 easy negatives topped out at -3.97, which implies a wide
margin. The real ceiling is **-0.61**, and that sits above the answerable minimum of
-1.98. The classes overlap. Perfect separation was never available, it was an artefact of
a test with no hard cases in it.

This is the third time this metric corrected downward, and every time it came from making
the test harder rather than making the system better:

| test | what it reported |
|---|---|
| 33 questions | 100% sensitivity |
| 197 questions | 95% sensitivity |
| 197 questions plus 42 real negatives | 95.4% sens / 100% spec, and the old threshold exposed at 61.9% spec |

The pattern is the point. **A guardrail's headline number describes the difficulty of its
test until proven otherwise.** A sample too small to contain your failure cases will
always tell you that you have none.

Calibration also found a bug in the eval set. Two of the original eight "out of scope"
questions were not out of scope. The corpus contains four documents referencing French
law, one titled `طلاق طبقا للقانون الفرنسى`, and three about Saudi labour law. The gate
was answering them correctly and I was scoring it as wrong.

## Choosing the cross-encoder

I got this wrong twice before getting it right.

### Wrong answer 1: trusting four examples

Before running anything at scale I probed `Mizan-Rerank-v1` on four hand-picked Arabic
passages. It looked spectacular. It scored a correct article at +6.16 where the incumbent
scored it -4.47, and it cleanly rejected an out-of-scope query the incumbent had wrongly
accepted. On that evidence it was the obvious pick.

At n=398, with four models re-scoring an identical cached candidate pool
([`reports/reranker_comparison_large-lookup.md`](../reports/reranker_comparison_large-lookup.md)):

| model | params | lookup r@1 | ms/query |
|---|---|---|---|
| none (RRF only) | | 0.319 | 0 |
| `BAAI/bge-reranker-base` | 278M | 0.379 | 1,198 |
| `ALJIACHI/Mizan-Rerank-v1` | 149M | **0.284** | 1,824 |
| `NAMAA-Space/Namaa-ARA-Reranker-V1` | 600M | **0.555** | 4,284 |

**Mizan is the worst arm tested, worse than using no reranker at all.** The four-passage
demo was noise dressed up as signal. If I had trusted it I would have shipped a model
that degrades retrieval while a genuinely strong one sat unevaluated. This is why I built
the large slice before running the comparison rather than after.

### Wrong answer 2: comparing against the wrong baseline

From that table I wrote in `config.py` that "the Arabic-native cross-encoder beats the
general one". **The general one I had tested was `bge-reranker-base`, the weak v1.** The
obvious comparison, against `bge-reranker-v2-m3`, never got run. That claim sat in a code
comment for weeks.

Round two ran it, on all 197 questions, again on one identical cached pool:

| model | recall@1 | recall@5 | MRR@10 | ms/query |
|---|---|---|---|---|
| none (RRF only) | 0.492 | 0.812 | 0.626 | 0 |
| `Namaa-ARA-Reranker-V1` | 0.650 | 0.924 | 0.765 | 3,867 |
| **`BAAI/bge-reranker-v2-m3`** | **0.736** | 0.924 | **0.814** | 4,205 |

**v2-m3 beats the Arabic fine-tune by 8.6 pp recall@1** (95% CI [+3.6, +13.7], p=0.001)
for 9% more latency. `recall@5` is identical for both, since they see the same candidate
pool, so this is purely an ordering win.

Namaa is architecturally identical to v2-m3 (XLM-R-large, 24 layers, hidden 1024, vocab
250002), so it is almost certainly an Arabic fine-tune of it. The fine-tune cost 8.6 pp.

## Two Arabic-specialised models, both beaten by their multilingual bases

The same pattern showed up independently on the embedding side. The case for
`GATE-AraBert-v1` was concrete. AraBERT's 64k Arabic vocabulary tokenises this corpus
more compactly than XLM-R (median 159 tokens against 208), so despite a 512-token limit
against `bge-m3`'s 8192 it truncates only 0.7% of chunks.

| metric | bge-m3 | GATE | delta | 95% CI | verdict |
|---|---|---|---|---|---|
| recall@1 | 0.650 | 0.604 | -4.6 pp | [-9.1, +0.0] | not established |
| recall@5 | 0.924 | 0.853 | -7.1 pp | [-11.7, -3.0] | **significantly worse** |
| recall@10 | 0.944 | 0.863 | -8.1 pp | [-12.7, -4.1] | **significantly worse** |
| MRR@10 | 0.765 | 0.710 | -5.4 pp | [-9.5, -1.7] | **significantly worse** |

On this corpus, **language coverage was never the binding constraint. Retrieval-objective
training was.** A cross-encoder trained on query and passage relevance transfers to Arabic
legal text better than an Arabic model trained on sentence similarity.

### I checked it was not a harness bug first

The obvious way to be wrong here is to have broken the challenger. So I checked. The index
reported `dim: 768` with GATE named in `dense_meta.json`, so queries really did use GATE
and not bge-m3. Pooling was mean, per GATE's own `1_Pooling/config.json`. The vector space
was healthy, and actually better spread than bge-m3's (mean cosine 0.378 against 0.504). A
well-formed embedding space that is simply worse at this task.

Three real bugs surfaced during that check, and **none of them would have raised an
error**. All three would have silently made GATE look bad:

1. The embedder hard-coded CLS pooling, which is right for bge-m3 and wrong for GATE.
2. `get_embedder()` ignored the model name, so GATE-built vectors would have been searched
   with bge-m3-encoded queries.
3. `index_dir` was not keyed by encoder, so the build would have overwritten two hours of
   bge-m3 embeddings.

The harness is better for having run this even though the model lost.

## "Reranking hurts" was never true

With `bge-reranker-base`, letting the cross-encoder reorder cost 15.2 pp of recall@1 and
8.4 pp of MRR@10 while making queries 15x slower. A probe had predicted it. The model
scored a correct article at -4.47 on an article-number lookup, which is a large share of
real legal traffic.

So I split the cross-encoder's two jobs. It orders results and it scores them. That model
was bad at the first and indispensable for the second, since its logit is the only score
in the pipeline with an absolute, thresholdable meaning. RRF kept the ordering and the
cross-encoder scored only the top 5 for the guardrail. That configuration is still in the
repo as `improved_score_only`.

Then swapping the model reversed the finding completely. With `bge-reranker-v2-m3`,
reordering beats RRF alone by **24.9 pp recall@1**.

**"Reranking hurts" was never true. "This reranker, on Arabic legal text, hurts" was
true.** Component-level conclusions drawn on one model instance do not transfer, and the
only reason I caught it is that the ablation harness made re-testing cheap.

## The corpus contains amended editions, and my eval was rewarding repealed law

The corpus repeats major statutes. I read that as redundancy and proposed deduplicating.
That was wrong, and correcting it needed domain knowledge rather than more measurement.
**Egyptian laws recur as successive amended editions**, the same rule with new provisions
added.

Measuring the three multi-edition families
([`scripts/21_detect_editions.py`](../scripts/21_detect_editions.py)):

| law | copies | what I found |
|---|---|---|
| الإجراءات الجنائية | 3 | **100% identical**, a true triplicate |
| القانون المدني | 3 | two identical, about 90% identical to the third |
| قانون المرافعات | 3 | two identical. Against the third, **up to 29% of shared articles differ**, and article 500 gains **245 words** |

The amended edition announces itself in its own preamble (`طبقا لأحدث التعديلات`,
`المعدل بالقانون رقم 76 لسنة 2007`), so recency is extractable deterministically with no
LLM involved.

### The bug this exposed

Retrieval-time deduplication keyed on a 300-character prefix. An amended article opens
identically then appends provisions, so it read as a duplicate and got suppressed in
favour of whichever edition ranked higher. Hundreds of chunks in the shipped index are
distinct texts sharing a 300-character opening, and every one of them was a deduplication
collision. **The pipeline had been dropping amended law.**

The key is now full normalised text, which still collapses the genuine redundancy it was
built for. 349 documents in the corpus are exact duplicates.

### The worse problem

52 of 197 questions have gold inside a multi-edition law, assigned with **no edition
policy**, meaning whichever document the question author happened to anchor on. In the one
family with explicit amendment evidence, **8 of 16 gold labels pointed at the superseded
text.**

That inverts what the metric rewards, and it showed up concretely. Adding the
edition-currency prior pushed `dq_041` from rank 1 to rank 4, because the prior correctly
promoted the text in force while gold pointed at the repealed version.

`eval_set_current.jsonl` re-points gold at the edition in force wherever the corpus states
one, and regenerates the probes from that text. It is written next to the original, never
over it. Co-equal families, like the Civil Code's copies where no member carries a version
marker, are left alone rather than ordered by guesswork.

One subtlety worth recording. Matching articles across editions cannot key on digits
alone. Gold `126 مكررا` and the current edition's `126 مكرر` are the same provision
spelled differently, while plain `126` is a different law. A digits-only match would have
"fixed" the label by pointing it at the wrong article.

**Two metrics, reported separately and never merged.** Rule recall asks whether retrieval
found the right provision in any edition. Edition currency asks whether it cited the text
still in force. Strict `recall@k` is left untouched, so a superseded article never counts
as a clean hit.

## Lemmatisation beat the reasoning I had written into the code

The lexical arm originally used prefix-only stemming, meaning strip `ال` and single-letter
clitics and never touch suffixes. I had written the justification into the code. Legal
Arabic distinguishes words by their suffixes, so `عقوبة` (a penalty) and `عقوبات`
(penalties, as in قانون العقوبات, the Penal Code) must not merge.

Linguistically that is true. Empirically it was the wrong call. CAMeL lemmatisation beat
it by **13.8 pp recall@1** (95% CI [+10.6, +17.3]).

CAMeL does merge `عقوبة` and `عقوبات`, exactly as I feared. The measurement just says that
unifying `قوانين` to `قانون`, `أحكام` to `حُكْم` and `يعاقب`/`عوقب` to `عاقَب` is worth far
more than that distinction costs.

And `root` stripping, the naive aggressive option, was statistically indistinguishable from
prefix-only (+0.8 pp, interval spanning zero). So the win comes from correct morphological
analysis, not from merging more aggressively. A defensible linguistic argument is a
hypothesis, not a result.

## fp16 is 4.3x slower than fp32 on this GPU

Normally "use half precision on a GPU" is free performance. Benchmarked on 256 chunks on a
GTX 1660 Ti:

| precision | batch | throughput |
|---|---|---|
| fp16 | 8 | 4.1 chunks/s |
| fp32 | 8 | **17.6 chunks/s** |

The cause is the card. The GTX 16 series is Turing TU116, the one Turing variant Nvidia
shipped without tensor cores. Half-precision GEMMs fall back to slow paths while still
paying conversion overhead. Setting `fp16=True` because "it's a GPU" would have turned a
40-minute indexing run into three hours. Detection is now automatic in
[`embeddings.py`](../src/arabic_legal_rag/embeddings.py).

## Four ideas I built, measured, and threw away

Each cost real GPU time. All are still in `config.py` as evaluated variants rather than
deleted, and `tests/test_shipped_is_best.py` requires every rejected variant to carry a
recorded reason.

**Contextual chunk enrichment.** Prepending genre and subject to each chunk before
embedding, the "contextual retrieval" idea. Two hours to re-embed 42,502 chunks. **Not
established on any of six metrics**, negative on four. The likely mechanism is that a
fixed 15-token boilerplate prefix dilutes the distinctive content of every chunk, and it
does the most damage on short articles where it is a large fraction of the text. The
failure was predictable from the failure analysis, since 66% of article chunks get no
subject label, and the wrong-law bucket it targeted was already covered by the citation
header.

**HyDE**, generating a hypothetical answer and retrieving on that. **Significantly worse
on 4 of 6 metrics.** It helps most on vague natural-language questions, and this corpus's
hard cases are precise citation lookups, where an invented answer just adds noise to a
query that was already lexically exact.

**Multi-query expansion.** **Significantly worse on recall@1** (-2.0 pp), everything else
inside the noise. Expanding a query that already names its law and article number can only
dilute it.

**`GATE-AraBert-v1` as the embedder.** Significantly worse on three metrics. Covered
above.

## A metric that conflated two different things

I first measured citation ambiguity as "14.1% of citations are ambiguous" and used that to
justify the sub-law provenance work.

That number was wrong, and wrong in the direction that made the work look more necessary.
It counted rulings, where several passages legitimately share one appeal citation. 3,543
appeals span multiple legal principles, exactly like paragraphs of one court case sharing
the case name. A shared citation there is correct behaviour, not ambiguity.

Restricting the metric to statute articles, where a citation genuinely should be unique,
gives the honest number. **19.00% of provisions were ambiguous within their own document,
and 0.00% are after adding `sub_law`.** The collision is fully resolved. What remains is
cross-document ambiguity, which is a different thing entirely, since those are amended
editions of the same law.

The fix was sound. The original headline was inflated by a metric that conflated two
different things, and I only caught it because the number looked too good for the size of
the problem.

Retrieval metrics were unchanged by this work, as expected. It corrects provenance, not
ranking.
