# Walkthrough

Read this before talking about the project. It is meant to be explainable, not
exhaustive, and it follows the order a technical conversation usually goes in: what
question, what design, what result, what would break it.

There are no scripted lines in here on purpose. Knowing the reasoning is what lets you
answer the question you were actually asked. A rehearsed sentence delivered at the wrong
moment is worse than saying nothing.

## The 30-second version

> Arabic legal retrieval has no benchmark. There is no labelled query and passage set for
> Egyptian law, so most of the work was building one I could trust. Then it kept
> contradicting things I had already concluded. Six of my own conclusions were wrong,
> including a safety guardrail I had published as 100% accurate that turned out to be
> 61.9%. The retrieval system I tested it on went from 0.38 to 0.78 rank-1 accuracy, all
> running locally on a 6GB laptop GPU.

## The question

**Given a retrieval task in a language and domain with no benchmark, how do you build
ground truth you can defend, and how do you know when your measurement is lying to you?**

That breaks into three sub-questions the project actually answers.

1. **Where can labels come from** that are not contaminated by the system being
   evaluated?
2. **What confounds does the obvious metric hide?** `recall@k` is not neutral between
   systems that retrieve different sized units.
3. **How do you detect that the labels themselves encode a wrong assumption?** That is
   what happened here. The gold pointed at repealed law.

The retrieval pipeline is the testbed, not the contribution.

## Experimental design

What was held constant, and why it matters.

**Ground truth is external.** Labels come from a second Hugging Face dataset that supplies
verbatim article text, and I locate that text inside the retrieval corpus by substring
search (512 of 553 articles, 92.6%). Nothing in the label pipeline touches the chunker, the
embedder or the retriever. This matters because the central comparison in the project is
between two chunking strategies, and a label built from either one would have decided that
comparison before I ran it.

**The match rule does not depend on boundaries.** Each gold article is reduced to four
probe keys sampled through its text, so a chunk covering the middle counts the same as one
covering the start. A "does it contain the opening line" test would have quietly rewarded
whichever chunker starts chunks where articles start.

**Model comparisons re-score one cached pool.** When I compared four cross-encoders,
retrieval ran once and each model re-scored the identical candidate list, so the
cross-encoder is the only variable. Same for the latency sweep, where each pool size
re-scores a prefix of the same list.

**Everything is paired.** Bootstrap resamples are paired on question, so shared difficulty
cancels out. Comparing two independent confidence intervals for overlap would be the wrong
test and a much weaker one.

**Every run records what "correct" meant.** A hash of the ground truth, covering doc ids,
article numbers and probes, is stored with the metrics, and the analysis scripts refuse to
pair runs whose hashes differ. Two of my eval sets share every question id and differ only
in which edition each gold points at. Nothing else would separate them.

## What happened, in order

### Baseline and the eval set

I built the obvious pipeline first, 512-token windows and dense only, so I would have
something to measure against. **0.376 recall@1.** Then I spent longer on the eval set than
on the pipeline.

### Chunking

Two facts came out of reading the corpus. **Zero newline characters** across all 2,434
documents, and two genres mixed together (6.6% statutes with numbered articles, 86.4% court
rulings organised by appeal).

The hard part is that `مادة` is both a heading ("Article 2:") and a citation ("article 549
of the Civil Code"), at 8,409 definite against 11,201 bare occurrences. Splitting on the
citation form cuts a ruling in half exactly where it quotes a law. Two independent signals
separate them: lexical context (headings are bare and the body comes next, citations are
definite and are followed by `من` naming another law), and sequence (real headings count
upward, 98% monotonic against 50% for citations).

That is **+7.6 pp**, and more importantly 92.4% of chunks can name their own source against
0% before. A chunk that cannot cite itself is useless in a legal answer.

### Hybrid retrieval

BM25 next to dense, fused by reciprocal rank. **+3.5 pp.**

The interesting result is the control. **BM25 alone reaches 0.391 recall@1 in 7ms**, which
is half the final accuracy at 1/600th of the cost. Legal queries are dense with exact
tokens. That is the bar any expensive method has to clear, and it is the kind of baseline
that usually goes unmeasured.

One implementation note worth knowing. BM25 here is a precomputed sparse matrix, not a
library. The weight of a term in a document depends only on the corpus and never on the
query, so it gets computed once at build time and scoring becomes summing a few columns of
a scipy matrix.

### The cross-encoder, and two wrong answers

**First mistake: trusting four examples.** A promising Arabic reranker looked spectacular
on four hand-picked passages. At n=398 it was the worst of four models tested, worse than
using no reranker at all. Four examples is noise, and it feels exactly like signal.

**Second mistake: the wrong control.** I concluded "the Arabic-native reranker beats the
general one" and wrote it in a config comment, where it sat for weeks. The general one I
had compared against was `bge-reranker-base`, the weak v1. Against `bge-reranker-v2-m3` the
Arabic fine-tune **loses by 8.6 pp**.

The same pattern held on the embedding side, where an Arabic-native encoder lost to
`bge-m3` on 3 of 6 metrics. Two Arabic-specialised models, both beaten by the multilingual
bases they were fine-tuned from. My reading is that **on this corpus, language coverage was
never the binding constraint. Retrieval-objective training was.** A model trained on query
and passage relevance transfers to Arabic legal text better than an Arabic model trained on
sentence similarity.

Before accepting the embedder result I checked it was not a harness bug. I verified the
index dimension, the pooling mode against the model's own config, and the spread of the
vector space. It was healthy, and actually better spread than the winner's. Three real bugs
surfaced during that check, none of which would have raised an error, and all three would
have silently made the challenger look worse.

Net effect: **+24.9 pp**, the largest single contribution, and the most expensive at 4.2s
against 0.18s per query.

### Ranking priors

recall@5 was 0.924 against recall@1 of 0.736, which means the answer was already retrieved
and just ordered wrong. So I classified the near-misses by what outranked them: 40.5% the
same law's wrong article, 24.3% a different law sharing the article number, 21.6% a court
ruling instead of a statute, 13.5% a superseded edition.

Three of those four have cheap deterministic fixes. Does the query name this chunk's law?
Is this a statute or a ruling? Is this edition in force? No GPU, no model, fully auditable.
**+4.6 pp** (p=0.006).

Two design points worth raising without being asked. The priors affect ordering only and
never the score reported downstream, because the confidence gate is calibrated on raw
cross-encoder logits and an adjusted score would silently invalidate it. And I set the
weights by judgement rather than tuning them, because fitting four parameters against the
same 197 questions I report the result on is circular at a 10 pp resolution.

### Editions, where the labels encoded a wrong assumption

Major statutes appear several times in the corpus. I read that as redundancy and was going
to deduplicate. Wrong. **Egyptian laws recur as successive amended editions**, one in force
and the rest repealed.

Two consequences. Retrieval-time deduplication keyed on a 300-character prefix, and an
amended article opens identically then appends provisions, so **the pipeline had been
dropping amended law**. And the eval set had no edition policy at all. In the one family
with explicit amendment markers, **8 of 16 gold labels pointed at the repealed text**, so
the metric was rewarding citation of law that no longer applies.

I handled it by writing a corrected eval set next to the original, never over it, so the
labelling change stays a paired comparison. And by reporting two metrics that never get
merged: did you find the right provision in any edition, and did you cite the text still in
force.

This is the finding no amount of statistical care would have produced. It needed reading
the documents.

### The guardrail, and the number I had to retract

The system refuses when confidence is below a calibrated threshold. It reported **100%
sensitivity and 100% specificity**, and I published that.

It was resting on **8** hand-written out-of-scope questions. So I wrote 40 harder ones, and
importantly I verified them rather than trusting them. Each candidate got retrieved for and
was kept only if the corpus genuinely could not answer it. Six were rejected because the
corpus could.

Against 42 negatives, the published threshold's specificity was **61.9%**, so 16 of 42
would have been answered confidently. The 8 easy negatives topped out at -3.97, implying a
wide margin. The real ceiling is -0.61, which sits above the answerable minimum of -1.98.
The classes overlap. Perfect separation was never available, it was an artefact of a test
with no hard cases in it.

Recalibrated to **95.4% / 100%**. The general lesson, that a sample too small to contain
your failure cases will always tell you that you have none, is the thing I would carry out
of this project.

### Things I measured and threw away

Contextual chunk enrichment (two GPU hours to re-embed 42,502 chunks, not established on
any of six metrics), HyDE (significantly worse on 4 of 6), multi-query expansion
(significantly worse on recall@1), and an Arabic-native embedder (significantly worse on 3
of 6). About half of what I built did not ship.

## Threats to validity

Raise these before you get asked. Knowing where your own result is soft is the clearest
signal you can give.

**The evaluation is largely self-referential.** Questions drafted by Qwen2.5. Negatives
written by me and screened against my own retriever. The faithfulness judge is the same
model family as the generator. Prior weights and edition policy set by my judgement. It is
a large apparatus resting on one person's calls, and those calls are correlated.

**Circularity in the priors result.** The `edition_currency` prior and the corrected gold
labels encode the same judgement, "prefer the text in force", so part of that prior's +4.6
pp is agreement with a policy I chose. The correction stands on its own terms and I
documented it before the prior existed, but the size of the effect depends on the
labelling.

**Question realism.** Leakage filtering bounds string-matching inflation (median overlap
0.26) but it does nothing about the fact that LLM-drafted questions encode a model's idea
of how people ask.

**Statistical power.** MDE is about 9.9 pp at n=197. The remaining improvements look like 3
to 5 pp, which is below the resolution of the test. The eval set, not the retriever, is
what limits further progress.

**Coverage.** 19 laws across 8 domains, not 1,997. Retrieval always runs against the full
corpus so the haystack is full size, but the needles are clustered.

**The rigour went where it was easiest.** I measured retrieval to three decimals and nearly
doubled it. Faithfulness sits at 0.845 with 56% of answers fully grounded, I measured it
once, and it is still future work. A methodology that improves the component you enjoy
measuring is not yet a methodology for improving systems. This is the criticism I would
lead with against my own project.

## Numbers to know cold

| | |
|---|---|
| corpus | 2,434 documents, about 25M tokens, 1,997 distinct law names, **zero newlines** |
| chunks | 42,502 article, against 25,189 fixed baseline |
| eval set | 197 answerable, 8 domains, plus 42 verified out-of-scope |
| recall@1 | 0.376 to **0.782** |
| MDE | about 9.9 pp at n=197 |
| largest contribution | cross-encoder reranking, +24.9 pp |
| cheapest useful thing | BM25 alone, 0.391 recall@1 in 7ms |
| guardrail | 95.4% sensitivity / 100% specificity on 42 negatives, was 61.9% specific on 8 |
| faithfulness | 0.845 mean, 56% fully grounded |
| judge validation | 75% detection overall, **50% on altered numbers** |
| tests | 331, no GPU or network |

## Questions you will get

**"Why not just use LangChain or LlamaIndex?"**
LangGraph composes the agent, but every node is a plain function you can test without a
graph runtime. The parts that determine quality, meaning chunking, retrieval and ranking,
are mine, because the whole point was to measure and change them. A framework that hides
those decisions hides the ones that mattered.

**"How do you know your eval is not leaking?"**
Labels come from an independent dataset located in the corpus by substring match, never
from my own chunker. LLM-drafted questions get scored for lexical overlap with their source
and rejected above a threshold, and median overlap among accepted questions is 0.26. I
publish that number because it is the main reason to distrust the set.

**"Is 0.782 good?"**
More than double the baseline everyone ships, so yes as a measurement of the changes. No,
as a claim about Egyptian law, because the eval covers 19 laws out of 1,997.

**"What is the weakest part?"**
Answer generation. Say the last threat to validity, about rigour going where it was
easiest, without being prompted.

**"What would you do next?"**
Expand the eval set first. At a 10 pp resolution the remaining 3 to 5 pp improvements are
not measurable, so building them would produce numbers I could not defend. Then
adjacent-article discrimination, since 40% of remaining failures are the right law and the
wrong neighbouring article and nothing in the pipeline targets it. Then faithfulness.

**"Tell me about something that went wrong."**
The guardrail. The correction was mine, it was material, and it made the project look
worse. Second choice is the reranker I picked from four examples.

**"What would you do differently?"**
Build the negative set before publishing any guardrail number, not after. And put the
ground-truth fingerprint check in one shared helper. I had it in the significance script and
not in the failure-analysis script, and the second one was quietly comparing against a run
scored on different labels.

## The point to lead with

Most of what I learned came from measurements that contradicted something I had already
written down, whether a code comment, a README claim, or a linguistic argument I was
confident in. The pipeline is ordinary. The harness that kept catching me is the part I
would build the same way again, and the part I would bring to a new problem.
