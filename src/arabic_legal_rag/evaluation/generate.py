"""Drafting candidate eval questions from HF-anchored seed articles.

**The bias this module exists to control.** The convenient way to build a RAG
eval set is to show an LLM a passage and ask it to write a question about it.
The resulting question inherits the passage's rare vocabulary, so retrieval then
succeeds by matching distinctive strings rather than by understanding the query
— and the reported recall is inflated in a way that no amount of careful
metric design will catch, because the leak is in the data.

Two countermeasures, both applied here:

1. The drafting prompt forbids quoting the article and asks for the phrasing a
   person would actually use.
2. Every draft is scored for **lexical leakage** — the longest run of consecutive
   content words shared with the source article, plus overall token overlap —
   and drafts above threshold are rejected. The surviving leakage statistics are
   written into the eval-set report, so the number is disclosed rather than
   hidden.

Drafts are *candidates*. They land in ``data/eval/candidates.jsonl`` for review
before promotion to the eval set — the spec is explicit that hand-editing is the
point, and an unreviewed LLM-generated eval set would be the exact "tutorial
assembly" failure the project is meant to avoid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..arabic import ARABIC_STOPWORDS, tokenize
from ..llm import OllamaLLM
from .dataset import EvalQuestion, GoldRef, make_probes
from .seed import SeedArticle

DRAFT_SYSTEM = (
    "أنت خبير قانوني مصري تساعد في بناء مجموعة اختبار لنظام بحث قانوني. "
    "مهمتك صياغة أسئلة واقعية بالعربية الفصحى."
)

DRAFT_PROMPT = """فيما يلي نص مادة قانونية من {law_title} (المادة {article_no}).

النص:
\"\"\"
{article_text}
\"\"\"

اكتب سؤالاً واحداً بالعربية يطرحه شخص حقيقي (مواطن أو محامٍ) وتكون هذه المادة هي مصدر إجابته.

قواعد إلزامية:
1. لا تقتبس أي عبارة حرفية من النص. أعد الصياغة بكلماتك.
2. اكتب السؤال كما يطرحه شخص لا يعرف نص المادة، أي بلغة عامة وليس بمصطلحات النص النادرة.
3. يجب أن يكون السؤال محدداً بحيث لا تجيب عنه أي مادة أخرى.
4. لا تذكر رقم المادة في السؤال.
5. اكتب أيضاً "خلاصة الإجابة" في جملة أو جملتين تلخص ما تنص عليه المادة.

أجب بصيغة JSON فقط بهذا الشكل:
{{"question": "...", "answer_gist": "..."}}"""

#: Style variant that deliberately *does* name the law and article number.
#: These are the queries where dense retrieval is weakest and BM25 earns its
#: place in the hybrid, so the eval set has to contain some or the hybrid's
#: advantage never shows up in the numbers.
LOOKUP_TEMPLATES = [
    "ماذا تنص عليه المادة {article_no} من {law_title}؟",
    "ما حكم المادة {article_no} في {law_title}؟",
    "اشرح لي مضمون المادة رقم {article_no} من {law_title}.",
]


@dataclass
class LeakageReport:
    """How much of the question is lifted from its source article."""

    #: Longest run of consecutive shared content words.
    longest_common_run: int
    #: Share of question content tokens also present in the article.
    token_overlap: float

    @property
    def too_leaky(self) -> bool:
        return self.longest_common_run >= 5 or self.token_overlap > 0.85

    def to_dict(self) -> dict:
        return {
            "longest_common_run": self.longest_common_run,
            "token_overlap": round(self.token_overlap, 3),
        }


def measure_leakage(question: str, article_text: str) -> LeakageReport:
    q = [t for t in tokenize(question, stem=False) if t not in ARABIC_STOPWORDS]
    a = tokenize(article_text, stem=False)
    if not q:
        return LeakageReport(0, 0.0)

    a_set = set(a)
    overlap = sum(1 for t in q if t in a_set) / len(q)

    # Longest run of question tokens appearing consecutively in the article.
    a_index: dict[str, list[int]] = {}
    for i, t in enumerate(a):
        a_index.setdefault(t, []).append(i)

    longest = 0
    for start in range(len(q)):
        for a_pos in a_index.get(q[start], []):
            run = 0
            while (
                start + run < len(q)
                and a_pos + run < len(a)
                and q[start + run] == a[a_pos + run]
            ):
                run += 1
            longest = max(longest, run)

    return LeakageReport(longest_common_run=longest, token_overlap=overlap)


@dataclass
class CandidateQuestion:
    seed_id: str
    question: str
    answer_gist: str
    style: str  # "natural" | "lookup"
    law_title: str
    article_no: str
    legal_domain: str
    doc_id: str
    leakage: dict
    accepted: bool
    reject_reason: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def draft_natural_question(llm: OllamaLLM, seed: SeedArticle) -> CandidateQuestion:
    payload = llm.generate_json(
        DRAFT_PROMPT.format(
            law_title=seed.law_title,
            article_no=seed.article_no,
            article_text=seed.article_text[:2500],
        ),
        system=DRAFT_SYSTEM,
        max_tokens=400,
    )
    question = str(payload.get("question", "")).strip()
    gist = str(payload.get("answer_gist", "")).strip()

    # Repair the trivially fixable defect before judging the rest, then apply
    # every remaining check independently. An elif chain here would let a draft
    # that merely forgot its question mark skip the leakage test entirely.
    if question and "؟" not in question and "?" not in question:
        question = question.rstrip(". ") + "؟"

    leak = measure_leakage(question, seed.article_text)
    reasons: list[str] = []
    if len(question) < 15:
        reasons.append("too short")
    if seed.article_no and seed.article_no in question:
        reasons.append("leaks the article number")
    if leak.too_leaky:
        reasons.append(
            f"lexical leakage (run={leak.longest_common_run}, "
            f"overlap={leak.token_overlap:.2f})"
        )
    reason = "; ".join(reasons)

    return CandidateQuestion(
        seed_id=seed.seed_id,
        question=question,
        answer_gist=gist,
        style="natural",
        law_title=seed.law_title,
        article_no=seed.article_no,
        legal_domain=seed.legal_domain,
        doc_id=seed.doc_id or "",
        leakage=leak.to_dict(),
        accepted=not reason,
        reject_reason=reason,
    )


def build_lookup_question(seed: SeedArticle, template_idx: int = 0) -> CandidateQuestion:
    """A deterministic article-number lookup question. No LLM involved."""
    question = LOOKUP_TEMPLATES[template_idx % len(LOOKUP_TEMPLATES)].format(
        article_no=seed.article_no, law_title=seed.law_title
    )
    gist = seed.article_text[:280].strip()
    return CandidateQuestion(
        seed_id=seed.seed_id,
        question=question,
        answer_gist=gist,
        style="lookup",
        law_title=seed.law_title,
        article_no=seed.article_no,
        legal_domain=seed.legal_domain,
        doc_id=seed.doc_id or "",
        leakage=measure_leakage(question, seed.article_text).to_dict(),
        accepted=True,
    )


def candidate_to_question(
    cand: CandidateQuestion, seed: SeedArticle, qid: str
) -> EvalQuestion:
    return EvalQuestion(
        qid=qid,
        question=cand.question,
        question_type="retrievable",
        gold=[
            GoldRef(
                doc_id=seed.doc_id or "",
                law_title=seed.law_title,
                article_no=seed.article_no,
                probes=make_probes(seed.article_text),
                seed_id=seed.seed_id,
            )
        ],
        answer_gist=cand.answer_gist,
        legal_domain=cand.legal_domain,
        notes=(
            "article-number lookup; exercises the sparse arm"
            if cand.style == "lookup"
            else f"natural phrasing; leakage={cand.leakage}"
        ),
    )


def write_candidates(cands: list[CandidateQuestion], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in cands:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
