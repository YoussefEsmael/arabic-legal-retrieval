# Edition currency — is the cited law still in force?

Run: `improved_priors`, 197 answerable questions, 31 edition families.

## Two metrics, because they fail independently

| k | strict recall@k | rule recall@k | gap |
|---|---|---|---|
| 1 | 0.782 | 0.807 | +2.5 pp |
| 5 | 0.919 | 0.929 | +1.0 pp |
| 10 | 0.939 | 0.949 | +1.0 pp |

*Strict recall* requires the retrieved text to contain the gold article's probes. *Rule recall* also credits the same article of the same statute in a different edition — the right provision, a different printing. The gap is what edition differences alone cost the headline number.

## Currency, where the corpus says which edition governs

Only families carrying an explicit amendment marker can be judged; **16** questions qualify.

- Cited the edition in force: **14/16**
- Cited a **superseded** edition: **2/16**

## The eval set is part of the problem

| gold points at | retrieved | n |
|---|---|---|
| current | current | 14 |
| current | **superseded** | 2 |

**0 of 16** of these questions have gold pointing at the superseded edition. The eval therefore *rewards* citing repealed text, and penalises retrieval that returns the amended text instead — the opposite of what a legal assistant should optimise for. This is a labelling defect, not a retrieval defect, and no existing metric could surface it: strict recall scores both editions purely on string overlap with whichever document the eval author happened to pick.

Fixing it means re-pointing gold at the current edition wherever the corpus states one, and regenerating probes from that text. That changes every historical number, so it belongs in a new eval-set version reported alongside the old, not a silent edit.

## Per-question detail

| qid | gold doc | current? | rule hit rank | cited current |
|---|---|---|---|---|
| `dq_034` | `doc_00177` | yes | 1 | yes |
| `dq_036` | `doc_00177` | yes | 1 | yes |
| `dq_037` | `doc_00177` | yes | 1 | yes |
| `dq_038` | `doc_00177` | yes | 1 | **no** |
| `dq_039` | `doc_00177` | yes | 1 | yes |
| `dq_041` | `doc_00177` | yes | 1 | yes |
| `dq_043` | `doc_00177` | yes | 1 | yes |
| `dq_044` | `doc_00177` | yes | 1 | yes |
| `dq_045` | `doc_00177` | yes | 1 | yes |
| `dq_046` | `doc_00177` | yes | 1 | yes |
| `dq_047` | `doc_00177` | yes | 2 | **no** |
| `dq_048` | `doc_00177` | yes | 1 | yes |
| `dq_049` | `doc_00177` | yes | 1 | yes |
| `dq_166` | `doc_00177` | yes | 1 | yes |
| `dq_168` | `doc_00177` | yes | 1 | yes |
| `dq_170` | `doc_00177` | yes | 1 | yes |
