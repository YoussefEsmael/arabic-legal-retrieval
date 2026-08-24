"""Streamlit demo — the agent, with its reasoning exposed.

Design decision worth naming: this UI shows the retrieval scores, the gate
decision and the node-by-node trace *by default*, not behind a debug toggle. For
a legal assistant the interesting question is never "what did it say" but "on
what basis", and a demo that hides the basis is demoing the wrong thing.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_legal_rag import config as C  # noqa: E402
from arabic_legal_rag.agent.graph import LegalAgent  # noqa: E402

st.set_page_config(page_title="مساعد قانوني مصري — Arabic Legal RAG", page_icon="⚖️",
                   layout="wide")

RTL = """
<style>
.rtl { direction: rtl; text-align: right; font-size: 1.05rem; line-height: 1.9; }
.src { direction: rtl; text-align: right; background: rgba(128,128,128,.08);
       border-right: 3px solid #888; padding: .6rem .9rem; margin: .4rem 0;
       border-radius: .3rem; }
.refused { border-right-color: #d9822b; }
</style>
"""
st.markdown(RTL, unsafe_allow_html=True)


def load_threshold() -> float:
    """Use the calibrated gate threshold if calibration has been run."""
    path = C.RESULTS_DIR / "guardrail_calibration.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["best_threshold"])
    return C.GuardrailConfig().min_top_score


@st.cache_resource(show_spinner="Loading indexes and models ...")
def load_agent(model: str, threshold: float, device: str) -> LegalAgent:
    # DEMO, not IMPROVED: a 15-candidate reranker pool is 2.4x faster with no
    # detectable recall@1 loss. See config.DEMO and reports/latency_sweep.md —
    # the eval path keeps the full 30.
    # ``embed_model``/``rerank_model`` must be carried over explicitly. Omitting
    # them silently falls back to the module defaults, which would load the
    # shipped index and then encode queries with a different model.
    cfg = C.PipelineConfig(
        name="demo",
        chunk=C.DEMO.chunk,
        retrieval=C.DEMO.retrieval,
        guardrail=C.GuardrailConfig(min_top_score=threshold),
        embed_model=C.DEMO.embed_model,
        rerank_model=C.DEMO.rerank_model,
    )
    agent = LegalAgent.from_config(cfg, model=model, embed_device=device)
    # Load every model now, inside the cached resource, so the first visitor's
    # query does not pay the cross-encoder's load cost: traced at 29.7s of a
    # 47.8s first query against 14.5s steady state.
    agent.warmup()
    return agent


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ الإعدادات")
    calibrated = load_threshold()
    model = st.selectbox(
        "نموذج التوليد",
        [C.GEN_MODEL, C.DEMO_GEN_MODEL],
        help="The 7B model is the dev/eval model. The 3B is what a CPU-only "
             "deployment would use — quality drops, latency becomes tolerable.",
    )
    threshold = st.slider(
        "حد الثقة (Confidence gate)",
        min_value=-12.0, max_value=12.0, value=float(calibrated), step=0.25,
        help="Below this reranker score the agent refuses instead of answering. "
             "Default is the calibrated value from scripts/06_calibrate_gate.py.",
    )
    device = st.radio("جهاز التضمين", ["cpu", "cuda"], index=0,
                      help="CPU keeps the GPU free for Ollama.")
    st.caption(f"Calibrated threshold: `{calibrated:.2f}`")

    st.divider()
    st.markdown(
        "**عن المشروع**\n\n"
        # Named from config, not hard-coded — the UI claiming one encoder while
        # serving another is the kind of drift nobody notices in a demo.
        f"بحث هجين (BM25 + {C.DEMO.embed_model.split('/')[-1]}) "
        "فوق نصوص قانونية مصرية، "
        "مع تقسيم على حدود المواد القانونية، وإعادة ترتيب، "
        "وبوابة ثقة تمنع الإجابة عند ضعف الأدلة."
    )

st.title("⚖️ مساعد قانوني مصري")
st.caption(
    "Retrieval-augmented agent over Egyptian legal texts — article-boundary "
    "chunking, hybrid retrieval, cross-encoder reranking, calibrated abstention."
)

# --------------------------------------------------------------------------

EXAMPLES = [
    "متى تجب النفقة للزوجة على زوجها؟",
    "ماذا تنص عليه المادة 22 من قانون الإجراءات الجنائية؟",
    "ما هي إجراءات الطلاق في القانون الفرنسي؟",
    "من أنت وما هي قدراتك؟",
]

cols = st.columns(len(EXAMPLES))
picked = None
for col, example in zip(cols, EXAMPLES):
    if col.button(example[:34] + "…", use_container_width=True):
        picked = example

query = st.chat_input("اكتب سؤالك القانوني بالعربية...") or picked

if query:
    agent = load_agent(model, threshold, device)

    st.markdown(f'<div class="rtl"><b>❯ {query}</b></div>', unsafe_allow_html=True)
    st.divider()

    # Streamed, because the wait is ~15s and a blank screen for all of it is the
    # difference between "thinking" and "broken". Citations resolve at ~4s, well
    # before the first token at ~11s, so the evidence appears while the answer is
    # still being written.
    status = st.empty()
    answer_box = st.empty()
    result = None
    parts: list[str] = []
    STATUS_AR = {
        "routing": "جارٍ تحليل السؤال...",
        "retrieving": "جارٍ البحث في النصوص القانونية...",
        "generating": "جارٍ صياغة الإجابة...",
    }
    for kind, payload in agent.answer_stream(query):
        if kind == "status":
            status.caption(STATUS_AR.get(payload, payload))
        elif kind == "token":
            parts.append(payload)
            answer_box.markdown(
                f'<div class="rtl">{"".join(parts)}</div>', unsafe_allow_html=True
            )
        elif kind == "done":
            result = payload
    status.empty()

    if result.refused:
        st.warning("🛡️ فعّلت بوابة الثقة — لم تكن الأدلة كافية للإجابة.")
    answer_box.markdown(f'<div class="rtl">{result.answer}</div>', unsafe_allow_html=True)

    left, right = st.columns([3, 2])

    with left:
        if result.sources:
            st.subheader("📚 المصادر المسترجعة")
            for i, s in enumerate(result.sources, start=1):
                with st.expander(f"[{i}] {s['citation']}  ·  score {s['score']:.2f}"):
                    st.markdown(f'<div class="src">{s["text"]}</div>',
                                unsafe_allow_html=True)
                    meta = {
                        "chunk_id": s["chunk_id"],
                        "score_type": s["score_type"],
                        "dense": s["dense_score"],
                        "bm25": s["bm25_score"],
                        "arm_ranks": s["arm_ranks"],
                    }
                    st.json(meta, expanded=False)

    with right:
        st.subheader("🔍 قرار الوكيل")
        st.metric("المسار", result.route)
        if result.gate:
            g = result.gate
            st.metric(
                "أعلى درجة ثقة",
                f"{g['top_score']:.2f}" if g["top_score"] is not None else "—",
                delta=f"threshold {g['threshold']:.2f}",
                delta_color="off",
            )
            (st.success if g["passed"] else st.error)(g["reason"])
        st.metric("زمن الاستجابة", f"{result.latency_s:.1f}s")

        st.markdown("**التتبّع (trace)**")
        for step in result.trace:
            step = dict(step)
            node = step.pop("node")
            st.caption(f"`{node}` — {step}")
