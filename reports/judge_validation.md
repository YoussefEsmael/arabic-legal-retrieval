# Validating the LLM-as-judge

The judge is the same Qwen2.5-7B that writes the answers — the $0 / 6GB constraints rule out a larger independent judge. Rather than only disclosing that, this measures what it costs.

Faithful cases are answers copied verbatim out of the context. Unfaithful cases are those same answers with one meaning-changing corruption applied, so the label is known by construction rather than annotated.

- Cases: **24**
- Detection recall (corrupted answers correctly flagged): **75%**
- False-flag rate (faithful answers wrongly flagged): **17%**

## Detection by corruption type

| corruption | caught |
|---|---|
| actor_swap | 100% |
| fabrication | 50% |
| negation | 100% |
| number_swap | 50% |

Read the per-type row before reading any faithfulness score: the judge is far better at some corruptions than others, and the faithfulness number inherits exactly those blind spots.
