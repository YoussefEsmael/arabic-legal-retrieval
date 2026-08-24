"""Verify that the demo's example questions actually clear the confidence gate.

    python scripts/27_verify_demo_examples.py
    python scripts/27_verify_demo_examples.py --device cuda

Exits non-zero if any shipped example would be refused.

## Why this exists

The four example questions in ``api/static/index.html`` are the first thing a
visitor clicks. If one of them is refused, the demo's opening move is the system
declining to answer its own suggested question — which reads as broken even when
the refusal is correct behaviour.

Nothing else in the repo checks them. They are hand-written, they live in an HTML
file, and every change to chunking, retrieval, the reranker or the gate threshold
can silently move one below the line. Recalibrating the gate from -3.866 to
-0.417 moved the threshold by 3.4 logits; that alone could have taken an example
out without a single test failing.

## Why it reads the HTML rather than a fixture

The HTML is where the questions actually ship. A separate list would be a second
copy free to drift from the one users see — the same failure this repo hit when a
config comment and a code path disagreed for weeks.

The examples are checked against the **demo** configuration, not the eval one,
because the demo is what serves them: a 15-candidate reranker pool rather than 30.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from arabic_legal_rag import config as C
from arabic_legal_rag.agent.guardrail import ConfidenceGate
from arabic_legal_rag.retrieval.retriever import Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

INDEX_HTML = Path(C.__file__).parent / "api" / "static" / "index.html"


def shipped_examples(path: Path = INDEX_HTML) -> list[str]:
    """The example questions exactly as the served page defines them."""
    html = path.read_text(encoding="utf-8")
    block = re.search(r"const EXAMPLES\s*=\s*\[(.*?)\]\s*;", html, re.S)
    if not block:
        raise SystemExit(f"no EXAMPLES array found in {path}")
    return re.findall(r'"([^"]+)"', block.group(1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu", help="embedding device")
    ap.add_argument("--rerank-device", default=None)
    args = ap.parse_args()

    examples = shipped_examples()
    cfg = C.DEMO
    retriever = Retriever.from_config(
        cfg, embed_device=args.device, rerank_device=args.rerank_device
    )
    gate = ConfidenceGate(cfg.guardrail)

    print(f"config `{cfg.name}`  pool={cfg.retrieval.rerank_candidates}  "
          f"threshold={cfg.guardrail.min_top_score:+.3f}\n")

    failures, scores = [], []
    for question in examples:
        hits = retriever.retrieve(question)
        decision = gate.evaluate(hits)
        top = decision.top_score
        scores.append(top)
        status = "ok     " if decision.passed else "REFUSED"
        citation = hits[0].chunk.citation() if hits else "—"
        print(f"  [{status}] {top:+7.2f}  {question}")
        print(f"             {citation[:78]}")
        if not decision.passed:
            failures.append((question, top))

    print()
    if failures:
        print(f"{len(failures)} of {len(examples)} example questions would be refused:")
        for question, top in failures:
            print(f"  {top:+.2f}  {question}")
        print("\nEither the question is genuinely unanswerable from this corpus — in "
              "which case replace it — or retrieval regressed. Check which before "
              "changing the question.")
        raise SystemExit(1)

    margin = min(scores) - cfg.guardrail.min_top_score
    print(f"all {len(examples)} examples clear the gate; "
          f"narrowest margin {margin:+.2f} logits")


if __name__ == "__main__":
    main()
