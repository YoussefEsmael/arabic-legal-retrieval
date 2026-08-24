# Search for a second Arabic legal ground-truth source

The curated eval set was entirely criminal law (33 questions from
`fr3on/eg-legal-instruction-following`, which despite its card's claim of
covering "personal status law" turned out to only have usable text for two
statutes — see below). Before falling back to hand-writing questions from the
corpus itself, three external candidates were checked and rejected. Recorded
here so the decision isn't re-litigated later without cause.

## Why `fr3on` alone was not enough

The dataset card lists "Criminal Law, Labor Law, Civil Law, Administrative Law"
and a Personal Status Law source with 51 articles. The actual data does not
match the card. Every row's `metadata.document_title` is one of three values:

| `document_title` | rows |
|---|---|
| `قانون الإجراءات الجنائية` (Criminal Procedure) | 1,992 |
| `قانون العقوبات ...` (Penal Code) | 1,988 |
| `"Unknown Document"` | 204 |

The 204 "Unknown Document" rows were checked directly (not assumed): all 204
have an **empty `input` field** — no article text at all, just an empty
placeholder that a downstream template still generated boilerplate output for.
204 = 51 articles × 4 task-type templates, which is suspiciously exactly the
personal-status article count the card claims — but the content itself was
never populated. The card overpromises; the usable data is two statutes.

## Candidates checked

### `kamalamarouche/Arabic_law_V0`
**Rejected — wrong jurisdiction.** Moroccan justice-system Q&A (court
structure, e-services), not Egyptian legislation. 40 rows, no license stated,
no construction methodology documented.

### `TawasulAI/egyptian-law-articles`
**Rejected — doesn't anchor into our corpus, and has its own quality problems.**
On paper this was the best-shaped candidate: 1,105 rows, Egyptian civil law,
`{number, text_ar}` fields — structurally identical to what `fr3on` supplied for
criminal law. Checked directly rather than taken on the card's description:

- **No license listed** on the dataset page.
- **Corrupted extraction.** Sample text contains stray `\xad` (soft hyphen)
  characters splitting Arabic letters mid-word: `لا�\xadق` where the source
  almost certainly reads `لاحق`. Consistent with a PDF-to-text pipeline that
  mishandled Arabic ligatures.
- **Does not anchor.** 100 sampled articles were normalised and searched
  against the full corpus text; only 1 located, even after stripping the
  `\xad` corruption and leading `(N)` markers before matching. This is not an
  encoding artifact — it means the *edition* of the civil code differs from
  the one in `dataflare/egypt-legal-corpus`, so the two cannot be used together
  without abandoning the project's rule that ground truth must be independently
  anchored, not merely asserted.

### Saudi Board of Grievances case dataset (via PMC12860909)
**Rejected — wrong jurisdiction, wrong content type.** Saudi Arabian
administrative/commercial/labour rulings (3,170 cases, CC BY licensed via
Kaggle). Even setting the jurisdiction mismatch aside, it contains case
summaries and judicial decisions, not verbatim statutory article text with
article numbers — the wrong shape for what this project needs.

## Broader context

[*Mind the Gap: A Review of Arabic Post-Training Datasets and Their
Limitations*](https://arxiv.org/abs/2507.14688) (Alkhowaiter et al., ArabicNLP
2025) independently reviewed the Arabic post-training dataset ecosystem on
Hugging Face and reports limited task diversity, inconsistent documentation,
and low community adoption across the board. That is consistent with what three
targeted searches here turned up: no ready-made, verified, multi-domain
Egyptian statutory dataset exists yet.

## Decision

No external dataset satisfies the project's own bar (right jurisdiction,
verbatim statute text, independently anchorable, documented license). The
domain-diverse expansion of the eval set is therefore built directly from
`dataflare/egypt-legal-corpus` — see `evaluation/domain_seed.py` for how gold
spans are extracted independently of the production chunker, which is the
substitute for the anchoring step an external dataset would otherwise have
provided.
