# Findings

Results that were not what I expected, including the ones that cost me a claim I
had already published.

---

## The guardrail was 61.9% specific, not 100%

The confidence gate originally reported **100% sensitivity and 100% specificity** at
threshold −3.866, calibrated on 197 answerable and **8** hand-written out-of-scope
questions. That number went into the README.

Eight negatives cannot validate a guardrail. So
[`scripts/26_build_adversarial_negatives.py`](../scripts/26_build_adversarial_negatives.py)
built 40 harder ones across eight attack types — absent domains, foreign
jurisdictions, invented statutes, future law, requests for advice rather than text,
questions about the assistant itself.

**Each candidate is verified rather than trusted.** Hand-written negatives fail in
the direction that flatters the system, so every candidate was retrieved for and kept
only if its top score fell below the 5th percentile of answerable questions. Six were
**rejected as negatives because the corpus can evidently answer them** — a question
about compound interest retrieves a court ruling about compound interest. 34
survived.

Against 42 negatives instead of 8:

| | at −3.866 (published) | at −0.417 (recalibrated) |
|---|---|---|
| sensitivity | 100% | 95.4% |
| specificity | **61.9%** | 100% |

**16 of 42 out-of-scope questions would have been answered confidently.** The
distributions say why: the 8 easy negatives topped out at −3.97, implying a wide
margin. The real ceiling is **−0.61**, which sits *above* the answerable minimum of
−1.98. The classes overlap. Perfect separation was never available; it was an
artefact of a test with no hard cases in it.

This is the **third** correction to this metric, each from making the test harder
rather than the system better:

| test | reported sensitivity |
|---|---|
| 33 questions | 100% |
| 197 questions | 95% |
| 197 questions + 42 real negatives | 95.4% sens / 100% spec — and the *old* threshold exposed at 61.9% spec |

The pattern is the point: **a guardrail's headline number describes the difficulty of
its test until proven otherwise.** A sample too small to contain your failure cases
will always report that you have none.

Calibration also caught a bug in the eval set itself. Two of the original eight
"out-of-scope" questions were not out of scope — the corpus contains four documents
referencing French law, one titled `طلاق طبقا للقانون الفرنسى`, and three on Saudi
labour law. The gate was answering them correctly and being scored as wrong.

---

## Choosing the cross-encoder

I got this wrong twice before getting it right.

### Wrong answer 1: trusting four examples

Before running anything at scale, I probed `Mizan-Rerank-v1` on four hand-picked
Arabic passages. It looked *spectacular* — it scored a correct article at +6.16 where
the incumbent scored it −4.47, and cleanly rejected an out-of-scope query the
incumbent had wrongly accepted. On that evidence it was the obvious pick.

At n=398, four arms re-scoring an **identical cached candidate pool**
([`reports/reranker_comparison_large-lookup.md`](../reports/reranker_comparison_large-lookup.md)):

| model | params | lookup r@1 | ms/query |
|---|---|---|---|
| none (RRF only) | — | 0.319 | 0 |
| `BAAI/bge-reranker-base` | 278M | 0.379 | 1,198 |
| `ALJIACHI/Mizan-Rerank-v1` | 149M | **0.284** | 1,824 |
| `NAMAA-Space/Namaa-ARA-Reranker-V1` | 600M | **0.555** | 4,284 |

**Mizan is the worst arm tested — worse than using no reranker at all.** The
four-passage demo was pure noise dressed as signal. Had it been trusted, the project
would have shipped a model that *degrades* retrieval while a genuinely strong one sat
unevaluated. This is why the large slice was built *before* the comparison.

### Wrong answer 2: comparing against the wrong baseline

From that table I wrote in `config.py` that "the Arabic-native cross-encoder beats the
general one." **The general one I tested was `bge-reranker-base` — the weak v1.** The
obvious comparison, against `bge-reranker-v2-m3`, was never run. That assertion sat in
a code comment for weeks.

Round two ran it, on all 197 questions, again on one identical cached pool:

| model | recall@1 | recall@5 | MRR@10 | ms/query |
|---|---|---|---|---|
| none (RRF only) | 0.492 | 0.812 | 0.626 | 0 |
| `Namaa-ARA-Reranker-V1` | 0.650 | 0.924 | 0.765 | 3,867 |
| **`BAAI/bge-reranker-v2-m3`** | **0.736** | 0.924 | **0.814** | 4,205 |

**v2-m3 beats the Arabic fine-tune by +8.6 pp recall@1** (95% CI [+3.6, +13.7],
p=0.001) for 9% more latency. `recall@5` is *identical* for both — same candidate pool
— so this is purely an ordering win.

Namaa is architecturally identical to v2-m3 (XLM-R-large, 24 layers, hidden 1024,
vocab 250002), so it is almost certainly an Arabic fine-tune **of** it. The fine-tune
cost 8.6 pp.

---

## Two Arabic-specialised models, both beaten by their multilingual bases

The same pattern appeared independently on the embedding side.
`GATE-AraBert-v1`'s case was concrete: AraBERT's 64k Arabic vocabulary tokenises this
corpus *more* compactly than XLM-R (median 159 tokens vs 208), so despite a 512-token
limit against `bge-m3`'s 8192 it truncates only 0.7% of chunks.

| metric | bge-m3 | GATE | delta | 95% CI | verdict |
|---|---|---|---|---|---|
| recall@1 | 0.650 | 0.604 | −4.6 pp | [−9.1, +0.0] | not established |
| recall@5 | 0.924 | 0.853 | −7.1 pp | [−11.7, −3.0] | **significantly worse** |
| recall@10 | 0.944 | 0.863 | −8.1 pp | [−12.7, −4.1] | **significantly worse** |
| MRR@10 | 0.765 | 0.710 | −5.4 pp | [−9.5, −1.7] | **significantly worse** |

On this corpus, **language coverage was never the binding constraint —
retrieval-objective training was.** A cross-encoder trained on query–passage relevance
transfers to Arabic legal text better than an Arabic model trained on sentence
similarity.

### Checking it was not a harness bug first

The obvious way to be wrong here is to have broken the challenger. So: the index
reported `dim: 768` with GATE named in `dense_meta.json` (queries used GATE, not
bge-m3), pooling was **mean** per its own `1_Pooling/config.json`, and the vector
space was healthy — GATE's is actually *better* spread than bge-m3's (mean cosine
0.378 vs 0.504). A well-formed embedding space, simply worse at this task.

Three real bugs surfaced in the process, **none of which would have raised an
error** — they would have silently made GATE look bad:

1. The embedder hard-coded **CLS pooling** (correct for bge-m3, wrong for GATE).
2. `get_embedder()` ignored the model name, so GATE-built vectors would have been
   searched with **bge-m3-encoded queries**.
3. `index_dir` was not keyed by encoder, so the build would have **overwritten** two
   hours of bge-m3 embeddings.

The harness is better for having run this even though the model lost.

---

## "Reranking hurts" was never true

With `bge-reranker-base`, letting the cross-encoder reorder *cost* 15.2 pp of recall@1
and 8.4 pp of MRR@10 while making queries 15× slower. A probe had predicted it: the
model scored a **correct** article at −4.47 on an article-number lookup, a large share
of real legal traffic.

The response was to split the cross-encoder's two jobs. It *orders* results and it
*scores* them; that model was bad at the first and indispensable for the second, since
its logit is the only score in the pipeline with an absolute, thresholdable meaning.
RRF kept the ordering, the cross-encoder scored only the top-5 for the guardrail. That
configuration is retained as `improved_score_only`.

Then swapping the model reversed the finding completely: with `bge-reranker-v2-m3`,
reordering beats RRF alone by **+24.9 pp recall@1**.

**"Reranking hurts" was never true. "This reranker, on Arabic legal text, hurts" was
true.** Component-level conclusions drawn on one model instance do not transfer, and
the only reason this was caught is that the ablation harness made re-testing cheap.

---

## The corpus contains amended editions, and the eval was rewarding repealed law

The corpus repeats major statutes. I initially read this as redundancy and proposed
deduplicating. That was wrong, and it took domain knowledge to correct: **Egyptian
laws recur as successive amended editions — the same rule with new provisions
added.**

Measuring the three multi-edition families
([`scripts/21_detect_editions.py`](../scripts/21_detect_editions.py)):

| law | copies | finding |
|---|---|---|
| الإجراءات الجنائية | 3 | **100% identical** — a true triplicate |
| القانون المدني | 3 | two identical, ~90% identical to the third |
| قانون المرافعات | 3 | two identical; vs the third, **up to 29% of shared articles differ** — article 500 gains **+245 words** |

The amended edition announces itself in its own preamble (`طبقا لأحدث التعديلات`,
`المعدل بالقانون رقم 76 لسنة 2007`), so recency is extractable deterministically, no
LLM required.

### The bug this exposed

Retrieval-time deduplication keyed on a **300-character prefix**. An amended article
opens identically and appends provisions — so it read as a duplicate and was suppressed
in favour of whichever edition ranked higher. Hundreds of chunks in the shipped index
are distinct texts sharing a 300-character opening; every one of them was a
deduplication collision. **The pipeline had been dropping amended law.**

The key is now full normalised text, which still collapses the genuine redundancy it
was built for (349 documents in the corpus are exact duplicates).

### The worse problem

52 of 197 questions have gold inside a multi-edition law, assigned with **no edition
policy** — whichever document the question author happened to anchor on. On the one
family with explicit amendment evidence, **8 of 16 gold labels pointed at the
superseded text.**

That inverts what the metric rewards, and it showed up concretely: adding the
edition-currency prior pushed `dq_041` from rank 1 to rank 4, because it correctly
promoted the text in force while gold pointed at the repealed version.

`eval_set_current.jsonl` re-points gold at the edition in force wherever the corpus
states one, regenerating probes from that text. It is written **alongside** the
original, never over it. Co-equal families — the Civil Code's copies, where no member
carries a version marker — are deliberately left alone rather than ordered by
guesswork.

One subtlety worth recording: matching articles across editions cannot key on digits
alone. Gold `126 مكررا` and the current edition's `126 مكرر` are the *same* provision
spelled differently, while plain `126` is a **different law**. A digits-only match
would have "fixed" the label by pointing it at the wrong article.

**Two metrics, reported separately and never merged:** *rule recall* (did retrieval
find the right provision, in any edition?) and *edition currency* (did it cite the
text still in force?). Strict `recall@k` is left untouched, so a superseded article
never counts as a clean hit.

---

## Lemmatisation beat the reasoning I had written into the code

The lexical arm originally used prefix-only stemming — remove `ال` and single-letter
clitics, never touch suffixes. The justification was written into the code: legal
Arabic distinguishes words by their suffixes, so `عقوبة` (a penalty) and `عقوبات`
(penalties, as in قانون العقوبات, the Penal Code) must not merge.

Linguistically that is true. Empirically it was the wrong call: CAMeL lemmatisation
beat it by **+13.8 pp recall@1** (95% CI [+10.6, +17.3]).

CAMeL *does* merge `عقوبة`/`عقوبات`, exactly as feared. The measurement simply says
that unifying `قوانين`→`قانون`, `أحكام`→`حُكْم` and `يعاقب`/`عوقب`→`عاقَب` is worth far
more than that distinction costs.

And `root` stripping — the naive aggressive option — was statistically
indistinguishable from prefix-only (+0.8 pp, CI spanning zero). So the win comes from
*correct morphological analysis*, not from merging more aggressively. A defensible
linguistic argument is a hypothesis, not a result.

---

## fp16 is 4.3× *slower* than fp32 on this GPU

Normally "use half precision on a GPU" is free performance. Benchmarked on 256 chunks,
GTX 1660 Ti:

| precision | batch | throughput |
|---|---|---|
| fp16 | 8 | 4.1 chunks/s |
| fp32 | 8 | **17.6 chunks/s** |

The cause is the card: the GTX 16-series is Turing TU116, the one Turing variant Nvidia
shipped *without* tensor cores. Half-precision GEMMs fall back to slow paths while
still paying conversion overhead. Setting `fp16=True` because "it's a GPU" would have
turned a 40-minute indexing run into three hours. Detection is now automatic in
[`embeddings.py`](../src/arabic_legal_rag/embeddings.py).

---

## Four ideas that were built, measured, and rejected

Each cost real GPU time. All are kept in `config.py` as evaluated variants rather than
deleted, and `tests/test_shipped_is_best.py` requires every rejected variant to carry
a recorded reason.

**Contextual chunk enrichment** — prepending genre and subject to each chunk before
embedding, the "contextual retrieval" idea. Two hours to re-embed 42,502 chunks. **Not
established on any of six metrics**, negative on four. Plausible mechanism: a fixed
~15-token boilerplate prefix dilutes the distinctive content of every chunk, worst on
short articles where it is a large fraction of the text. The failure was *predictable
from the failure analysis* — 66% of article chunks get no subject label, and the
wrong-law bucket it targeted was already covered by the citation header.

**HyDE** (generate a hypothetical answer, retrieve on that) — **significantly worse on
4 of 6 metrics**. It helps most on vague natural-language questions and this corpus's
hard cases are precise citation lookups, where an invented answer adds noise to a query
that was already lexically exact.

**Multi-query expansion** — **significantly worse on recall@1** (−2.0 pp), everything
else inside the noise. Expanding a query that already names its law and article number
can only dilute it.

**`GATE-AraBert-v1` as the embedder** — significantly worse on three metrics. See above.

---

## A metric that conflated two different things

I first measured citation ambiguity as "14.1% of citations are ambiguous" and used
that to justify the sub-law provenance work.

That number was wrong, and wrong in the direction that made the work look more
necessary. It counted **rulings**, where several passages legitimately share one appeal
citation — 3,543 appeals span multiple legal principles, exactly like paragraphs of one
court case sharing the case name. A shared citation there is correct behaviour, not
ambiguity.

Restricting the metric to statute articles, where a citation genuinely should be
unique, gives the honest measurement: **19.00% of provisions were ambiguous within
their own document, and 0.00% are after adding `sub_law`** — the collision is fully
resolved. What remains is cross-document ambiguity, which is a different thing
entirely: those are amended editions of the same law.

The fix was sound. The original headline was inflated by a metric that conflated two
different things, and I only caught it because the number seemed too good for the size
of the problem.

Retrieval metrics were unchanged by this work, as expected — it corrects provenance,
not ranking.
