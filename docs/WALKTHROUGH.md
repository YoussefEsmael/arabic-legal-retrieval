# Walkthrough — the project in plain language

Read this before talking about the project. It is written to be *explainable*, not
exhaustive, and it is organised the way a research conversation actually goes: what
question, what design, what result, what would break it.

It deliberately contains no scripted lines. Knowing the reasoning is what lets you
answer the question you were actually asked; a rehearsed sentence delivered at the
wrong moment is worse than nothing.

---

## The 30-second version

> Arabic legal retrieval has no benchmark — no labelled query–passage set exists for
> Egyptian law. So most of the work was building one I could trust, and then finding
> out that it kept contradicting things I'd already concluded. Six of my own
> conclusions were wrong, including a safety guardrail I'd published as 100% accurate
> that turned out to be 61.9%. The retrieval system it was tested on went from 0.38 to
> 0.78 rank-1 accuracy, running entirely locally on a 6GB laptop GPU.

---

## The research question

**Given a retrieval task in a language and domain with no benchmark, how do you build
ground truth you can defend — and how do you know when your measurement is lying to
you?**

That decomposes into three sub-questions this project actually answers:

1. **Where can labels come from** that are not contaminated by the system being
   evaluated?
2. **What confounds does the obvious metric hide?** (`recall@k` is not neutral between
   systems that retrieve differently sized units.)
3. **How do you detect that the labels themselves encode a wrong assumption?** — which
   is what happened here: the gold pointed at repealed law.

The retrieval pipeline is the testbed, not the contribution.

---

## Experimental design

What was held constant, and why it matters.

**Ground truth is external.** Labels come from a second Hugging Face dataset that
supplies verbatim article text; that text is located inside the retrieval corpus by
substring search (512 of 553 articles, 92.6%). Nothing in the label pipeline touches
the chunker, embedder or retriever. This matters because the project's central
comparison is *between two chunking strategies* — a label derived from either would
have decided the comparison before running it.

**The match predicate is boundary-invariant.** Each gold article is reduced to four
probe keys sampled through its text, so a chunk covering the middle counts as readily
as one covering the head. A "does it contain the opening line" test would have silently
rewarded whichever chunker starts chunks where articles start.

**Model comparisons re-score one cached candidate pool.** When four cross-encoders were
compared, retrieval ran *once* and each model re-scored the identical candidate list, so
the cross-encoder is the only variable. Same for the latency sweep: each pool size
re-scores a prefix of the same list.

**Everything is paired.** Bootstrap resamples are paired on question, so shared
difficulty cancels. Comparing two independent confidence intervals for overlap would be
the wrong test and much weaker.

**Every run records what "correct" meant.** A hash of the ground truth — doc ids,
article numbers, probes — is stored with the metrics, and the analysis scripts refuse to
pair runs whose hashes differ. Two eval sets here share every question id and differ
*only* in which edition each gold points at; nothing else would separate them.

---

## What happened, in order

### Baseline and the eval set

Built the obvious pipeline first — 512-token windows, dense only — to have something to
be measured against. **0.376 recall@1.** Then spent longer on the eval set than on the
pipeline.

### Chunking

Two facts from reading the corpus: **zero newline characters** across all 2,434
documents, and two genres mixed together (6.6% statutes with numbered articles, 86.4%
court rulings organised by appeal).

The hard part is that `مادة` is both a heading ("Article 2:") and a citation ("article
549 of the Civil Code") — 8,409 definite against 11,201 bare occurrences. Splitting on
the citation form cuts a ruling in half exactly where it quotes a law. Two independent
signals separate them: lexical context (headings are bare and followed by the body;
citations are definite and followed by `من` naming another law), and sequence (real
headings count upward, 98% monotonic vs 50% for citations).

**+7.6 pp**, and more importantly 92.4% of chunks can name their own source versus 0%.
A chunk that cannot cite itself is useless in a legal answer.

### Hybrid retrieval

BM25 alongside dense, fused by reciprocal rank. **+3.5 pp.**

The interesting result is the control: **BM25 alone reaches 0.391 recall@1 in 7 ms** —
half the final system's accuracy at 1/600th the cost. Legal queries are dense with exact
tokens. That is the bar any expensive method has to clear, and it is the kind of
baseline that usually goes unmeasured.

Implementation note worth knowing: BM25 here is a precomputed sparse matrix, not a
library. The weight of a term in a document depends only on the corpus, never the query,
so it is computed once at build time and scoring becomes summing a few columns of a
scipy matrix.

### The cross-encoder — two wrong answers before the right one

**First error: trusting four examples.** A promising Arabic reranker looked spectacular
on four hand-picked passages. At n=398 it was the *worst* of four models tested — worse
than using no reranker at all. Four examples is noise and it feels exactly like signal.

**Second error: the wrong control.** I concluded "the Arabic-native reranker beats the
general one" and wrote it in a config comment, where it sat for weeks. The "general one"
I had compared against was `bge-reranker-base` — the weak v1. Against `bge-reranker-v2-m3`
the Arabic fine-tune **loses by 8.6 pp**.

The same pattern held on the embedding side: an Arabic-native encoder lost to `bge-m3`
on 3 of 6 metrics. Two Arabic-specialised models, both beaten by the multilingual bases
they were fine-tuned from. The interpretation: **on this corpus, language coverage was
never the binding constraint — retrieval-objective training was.** A model trained on
query–passage relevance transfers to Arabic legal text better than an Arabic model
trained on sentence similarity.

Before accepting the embedder result I checked it was not a harness bug — verified the
index dimension, the pooling mode against the model's own config, and the spread of the
vector space. It was healthy, and *better* spread than the winner's. Three real bugs
surfaced during that check, none of which would have raised an error; all three would
have silently made the challenger look worse.

Net: **+24.9 pp**, the largest single contribution, and the most expensive at 4.2s
against 0.18s per query.

### Ranking priors

recall@5 was 0.924 against recall@1 of 0.736 — the answer was already retrieved and
merely ordered wrong. So I classified the near-misses by *what outranked them*: 40.5%
the same law's wrong article, 24.3% a different law sharing the article number, 21.6% a
court ruling instead of a statute, 13.5% a superseded edition.

Three of those four have cheap deterministic fixes — does the query name this chunk's
law? is this a statute or a ruling? is this edition in force? No GPU, no model, fully
auditable. **+4.6 pp** (p=0.006).

Two design points worth raising unprompted: the priors affect *ordering only*, never the
score reported downstream, because the confidence gate is calibrated on raw
cross-encoder logits and an adjusted score would silently invalidate it. And the weights
were set by judgement rather than tuned, because fitting four parameters against the
same 197 questions the result is reported on is circular at a ~10 pp resolution.

### Editions — when the labels encode a wrong assumption

Major statutes appear several times in the corpus. I read that as redundancy and
proposed deduplicating. Wrong: **Egyptian laws recur as successive amended editions**,
one in force and the others repealed.

Two consequences. Retrieval-time deduplication keyed on a 300-character prefix, and an
amended article opens identically and appends provisions — so **the pipeline had been
dropping amended law**. And the eval set had no edition policy at all: in the one family
with explicit amendment markers, **8 of 16 gold labels pointed at the repealed text**,
so the metric was rewarding citation of law that no longer applies.

Handled by writing a corrected eval set *alongside* the original — never over it, so the
labelling change stays a paired comparison — and reporting two metrics that are never
merged: did you find the right provision (any edition), and did you cite the text still
in force.

This is the finding no amount of statistical care would have produced. It required
reading the documents.

### The guardrail — the number I had to retract

The system refuses when confidence is below a calibrated threshold. It reported **100%
sensitivity and 100% specificity**, and I published that.

It was resting on **8** hand-written out-of-scope questions. So I wrote 40 harder ones
and — importantly — *verified* rather than trusted them: each candidate was retrieved
for and kept only if the corpus genuinely could not answer it. Six were rejected because
the corpus could.

Against 42 negatives, the published threshold's specificity was **61.9%** — 16 of 42
would have been answered confidently. The 8 easy negatives topped out at −3.97, implying
a wide margin; the real ceiling is −0.61, which sits *above* the answerable minimum of
−1.98. The classes overlap. Perfect separation was never available; it was an artefact
of a test with no hard cases in it.

Recalibrated to **95.4% / 100%**. The general lesson — a sample too small to contain
your failure cases will always report that you have none — is the thing to carry out of
this project.

### Things measured and thrown away

Contextual chunk enrichment (two GPU hours to re-embed 42,502 chunks; not established on
any of six metrics), HyDE (significantly worse on 4 of 6), multi-query expansion
(significantly worse on recall@1), an Arabic-native embedder (significantly worse on 3
of 6). About half of what I built did not ship.

---

## Threats to validity

Raise these before you are asked. Knowing where your own result is soft is the single
clearest signal of research maturity.

**The evaluation is substantially self-referential.** Questions drafted by Qwen2.5.
Negatives written by me and screened against my own retriever. The faithfulness judge is
the same model family as the generator. Prior weights and edition policy set by my
judgement. It is a large apparatus resting on one person's correlated calls.

**Circularity in the priors result.** The `edition_currency` prior and the corrected
gold labels encode the same judgement — "prefer the text in force" — so part of that
prior's +4.6 pp is agreement with a policy I chose. The correction is defensible on its
own terms and was documented before the prior existed, but the magnitude is
labelling-dependent.

**Question realism.** Leakage filtering bounds string-matching inflation (median overlap
0.26) but does nothing about the fact that LLM-drafted questions encode a model's idea
of how people ask.

**Statistical power.** MDE ~9.9 pp at n=197. The remaining improvements are projected at
3–5 pp, i.e. below the resolution of the test. The eval set, not the retriever, is the
binding constraint on further progress.

**Coverage.** 19 laws across 8 domains, not 1,997. Retrieval always runs against the
full corpus so the haystack is full-size, but the needles are clustered.

**The rigor went where it was easiest.** Retrieval was measured to three decimals and
nearly doubled. Faithfulness sits at 0.845 with 56% of answers fully grounded, was
measured once, and is still future work. A methodology that improves the component it
enjoys measuring is not yet a methodology for improving systems. This is the criticism I
would lead with against my own project.

---

## Numbers to know cold

| | |
|---|---|
| corpus | 2,434 documents, ~25M tokens, 1,997 distinct law names, **zero newlines** |
| chunks | 42,502 (article) vs 25,189 (fixed baseline) |
| eval set | 197 answerable, 8 domains, + 42 verified out-of-scope |
| recall@1 | 0.376 → **0.782** |
| MDE | ~9.9 pp at n=197 |
| largest contribution | cross-encoder reranking, +24.9 pp |
| cheapest useful thing | BM25 alone, 0.391 recall@1 in 7 ms |
| guardrail | 95.4% sensitivity / 100% specificity on 42 negatives (was 61.9% specific on 8) |
| faithfulness | 0.845 mean, 56% fully grounded |
| judge validation | 75% detection overall, **50% on altered numbers** |
| tests | 331, no GPU or network |

---

## Questions you will get

**"Why not just use LangChain / LlamaIndex?"**
LangGraph composes the agent, but every node is a plain function testable without a graph
runtime. The parts that determine quality — chunking, retrieval, ranking — are mine,
because the point was to measure and change them. A framework that hides those decisions
hides the ones that mattered.

**"How do you know your eval isn't leaking?"**
Labels come from an independent dataset located in the corpus by substring match, never
from my own chunker. LLM-drafted questions are scored for lexical overlap with their
source and rejected above threshold; median overlap among accepted questions is 0.26. I
publish that number because it is the main reason to distrust the set.

**"Is 0.782 good?"**
More than double the baseline everyone ships, so yes as a measurement of the changes.
No, as a claim about Egyptian law — the eval covers 19 laws out of 1,997.

**"What's the weakest part?"**
Answer generation. See threats to validity — and say the last one, about rigor going
where it was easiest, unprompted.

**"What would you do next?"**
Expand the eval set first. At ~10 pp resolution the remaining 3–5 pp improvements are not
measurable, so building them would produce numbers I could not defend. Then
adjacent-article discrimination — 40% of remaining failures are the right law and the
wrong neighbouring article, and nothing in the pipeline targets it. Then faithfulness.

**"Tell me about something that went wrong."**
The guardrail. The correction was mine, it was material, and it made the project look
worse. Second choice: the reranker chosen from four examples.

**"What would you do differently?"**
Build the negative set before publishing any guardrail number, not after. And put the
ground-truth fingerprint check in one shared helper — I had it in the significance script
and not in the failure-analysis script, and the second one was quietly comparing against
a run scored on different labels.

---

## The single point to lead with

Most of what this project taught me came from measurements that contradicted something I
had already written down — a code comment, a README claim, a linguistic argument I was
confident in. The pipeline is ordinary. The harness that kept catching me is the part I
would build the same way again, and the part I would bring to a new problem.
