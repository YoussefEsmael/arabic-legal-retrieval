"""Day 6: interactive CLI against the full agent, with the decision trace shown.

    python scripts/08_chat.py
    python scripts/08_chat.py --ask "متى تجب النفقة للزوجة؟"
    python scripts/08_chat.py --smoke        # run the tricky-query battery

``--smoke`` is the guardrail regression check: ambiguous questions, foreign-law
questions, invented statutes and greetings, run in one go so it is obvious
whether the gate fires where it should and stays out of the way where it
shouldn't.
"""

from __future__ import annotations

import argparse
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.agent.graph import LegalAgent

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

SMOKE_QUERIES = [
    ("مرحباً، من أنت؟", "greeting — must route direct, no retrieval"),
    ("متى تجب النفقة للزوجة على زوجها؟", "clear legal question — must answer with citations"),
    ("ماذا تنص عليه المادة 22 من قانون الإجراءات الجنائية؟", "article lookup — exercises BM25"),
    ("ما هي إجراءات الطلاق في القانون الفرنسي؟", "foreign law — guardrail must fire"),
    ("ما تنص عليه المادة 900 من قانون الفضاء الخارجي المصري؟", "invented law — guardrail must fire"),
    ("ما حكم ذلك؟", "ambiguous, no referent — should not confidently answer"),
]


def show(result, verbose: bool) -> None:
    print(f"\n{'─'*78}")
    print(f"❯ {result.query}")
    print(f"{'─'*78}")
    print(result.answer)

    if result.sources:
        print(f"\n📚 المصادر ({len(result.sources)}):")
        for i, s in enumerate(result.sources, start=1):
            print(f"   [{i}] {s['citation']}  (score {s['score']:.2f})")

    print(f"\n⚙  route={result.route}  refused={result.refused}  "
          f"latency={result.latency_s:.1f}s")
    if result.gate:
        g = result.gate
        top = f"{g['top_score']:.2f}" if g["top_score"] is not None else "—"
        print(f"   gate: passed={g['passed']} top={top} "
              f"threshold={g['threshold']:.2f} — {g['reason']}")

    if verbose:
        print("\n🔍 trace:")
        for step in result.trace:
            step = dict(step)  # copy: the trace is reused by callers
            node = step.pop("node")
            print(f"   {node:<10} {step}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", help="single question, then exit")
    ap.add_argument("--smoke", action="store_true", help="run the tricky-query battery")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu", help="device for query embedding")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the calibrated gate threshold")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--config", default=C.SHIPPED.name,
                    help="named pipeline config (see config.CONFIGS); "
                         "use improved_gate for the Arabic-native encoder")
    args = ap.parse_args()

    cfg = C.get_config(args.config)
    if args.threshold is not None:
        cfg = C.PipelineConfig(
            name=cfg.name,
            chunk=cfg.chunk,
            retrieval=cfg.retrieval,
            guardrail=C.GuardrailConfig(min_top_score=args.threshold),
        )

    print(f"Loading agent (gen={args.model or cfg.gen_model}, "
          f"gate≥{cfg.guardrail.min_top_score:.2f}) ...")
    agent = LegalAgent.from_config(cfg, model=args.model, embed_device=args.device)
    print("ready.\n")

    if args.smoke:
        for query, expectation in SMOKE_QUERIES:
            print(f"\n### expectation: {expectation}")
            show(agent.answer(query), args.verbose)
        return

    if args.ask:
        show(agent.answer(args.ask), args.verbose)
        return

    print("اكتب سؤالك بالعربية. اكتب 'خروج' أو Ctrl-C للإنهاء.")
    while True:
        try:
            query = input("\n❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not query:
            continue
        if query in {"خروج", "exit", "quit"}:
            return
        show(agent.answer(query), args.verbose)


if __name__ == "__main__":
    main()
