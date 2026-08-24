"""Verifying that a drafted question actually, unambiguously matches its gold article.

**The gap this closes.** Everything upstream of this module establishes that a
gold *span* is real, verbatim Egyptian legal text at a real corpus location —
that part never touches an LLM (see ``seed.py`` and ``domain_seed.py``). But
the *question* is LLM-phrased from that span, and phrasing can go wrong in a
way leakage-filtering does not catch: a question can be true of its source
article and *also* true of several other articles — "similar words, different
context" is exactly the risk. A leakage filter only checks the question isn't
copying the article's wording; it says nothing about whether the question
uniquely identifies that article as the answer.

**Why this is checked, not assumed.** The same discipline used for the
faithfulness judge applies here: an unvalidated correctness check is worse than
no check, because it launders a false sense of rigor. ``build_calibration_set``
manufactures pairs whose correspondence is known by construction — a question
paired with its real source article (should be judged "answers it") and the
same question paired with an unrelated article from a different domain (should
be judged "does not answer it, or not specifically"). Running the checker over
both tells us its actual detection rate before it is trusted on the real data.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..llm import LLMError, OllamaLLM

CHECK_SYSTEM = (
    "أنت مراجع قانوني صارم. مهمتك التحقق مما إذا كان نص مادة قانونية معينة "
    "يجيب فعلاً وبشكل محدد عن سؤال معين، أم أن التطابق سطحي أو عام."
)

CHECK_PROMPT = """نص المادة القانونية:
\"\"\"
{article_text}
\"\"\"

السؤال:
\"\"\"
{question}
\"\"\"

أجب عن ثلاثة أسئلة:
1. "answers": هل يحتوي نص المادة أعلاه على إجابة واضحة لهذا السؤال تحديداً؟
2. "specific": إذا كانت الإجابة نعم، هل الإجابة خاصة بهذه المادة تحديداً، أم أن
   السؤال عام لدرجة أن أي مادة أخرى في مجال قانوني مختلف قد "تجيب" عنه أيضاً
   بنفس الدرجة (مثال: سؤال عام جداً مثل "ما العقوبة؟" بدون تحديد الجريمة)؟
3. "reason": فسّر إجابتك في جملة واحدة.

أجب بصيغة JSON فقط:
{{"answers": true او false, "specific": true او false, "reason": "..."}}"""


@dataclass
class CorrespondenceResult:
    answers: bool
    specific: bool
    reason: str
    error: str | None = None

    @property
    def valid(self) -> bool:
        """A question is trustworthy only if it is both answered *and* specific."""
        return self.error is None and self.answers and self.specific

    def to_dict(self) -> dict:
        return {
            "answers": self.answers,
            "specific": self.specific,
            "reason": self.reason,
            "error": self.error,
        }


def check_correspondence(
    llm: OllamaLLM, question: str, article_text: str
) -> CorrespondenceResult:
    try:
        payload = llm.generate_json(
            CHECK_PROMPT.format(article_text=article_text[:2000], question=question),
            system=CHECK_SYSTEM,
            max_tokens=250,
        )
    except LLMError as exc:
        return CorrespondenceResult(False, False, "", error=str(exc))

    return CorrespondenceResult(
        answers=bool(payload.get("answers")),
        specific=bool(payload.get("specific")),
        reason=str(payload.get("reason", ""))[:300],
    )


# --------------------------------------------------------------------------
# Calibration — manufacture known-label pairs before trusting the checker
# --------------------------------------------------------------------------


@dataclass
class CorrespondenceCase:
    case_id: str
    question: str
    article_text: str
    #: Known by construction: True for a question paired with its real source
    #: article, False for the same question paired with an unrelated one.
    should_match: bool


@dataclass
class CorrespondenceCalibration:
    n_cases: int
    #: Of genuinely matching pairs, how many the checker confirmed.
    true_positive_rate: float
    #: Of deliberately mismatched pairs, how many the checker correctly rejected.
    true_negative_rate: float
    threshold_note: str = "valid = answers AND specific"

    def to_dict(self) -> dict:
        return {
            "n_cases": self.n_cases,
            "true_positive_rate": round(self.true_positive_rate, 4),
            "true_negative_rate": round(self.true_negative_rate, 4),
            "threshold_note": self.threshold_note,
        }


def build_calibration_cases(
    questions: list[tuple[str, str, str]],  # (question, article_text, domain)
    n: int = 30,
    seed: int = 0,
) -> list[CorrespondenceCase]:
    """Half real (question, its own article) pairs; half (question, an
    unrelated article from a *different* domain) mismatches.

    Cross-domain swapping deliberately makes the negative cases easy to reject
    correctly — that is the point. It measures whether the checker can catch
    the *obvious* failure at all; it does not claim to measure near-miss
    detection (a question answered by a neighbouring article in the *same*
    law), which is a harder problem addressed separately as a roadmap item.
    """
    rng = random.Random(seed)
    pool = list(questions)
    rng.shuffle(pool)
    pool = pool[: max(n, 2)]

    cases: list[CorrespondenceCase] = []
    for i, (question, article, domain) in enumerate(pool):
        if i % 2 == 0:
            cases.append(CorrespondenceCase(f"pos_{i:03d}", question, article, True))
        else:
            other = next(
                (a for q2, a, d2 in pool if d2 != domain and a != article), None
            )
            if other is None:
                continue
            cases.append(CorrespondenceCase(f"neg_{i:03d}", question, other, False))
        if len(cases) >= n:
            break
    return cases


def run_calibration(
    llm: OllamaLLM, cases: list[CorrespondenceCase]
) -> tuple[CorrespondenceCalibration, list[dict]]:
    rows: list[dict] = []
    for case in cases:
        result = check_correspondence(llm, case.question, case.article_text)
        rows.append(
            {
                "case_id": case.case_id,
                "should_match": case.should_match,
                "checker_said_valid": result.valid,
                **result.to_dict(),
            }
        )

    valid_rows = [r for r in rows if r["error"] is None]
    positives = [r for r in valid_rows if r["should_match"]]
    negatives = [r for r in valid_rows if not r["should_match"]]

    return (
        CorrespondenceCalibration(
            n_cases=len(valid_rows),
            true_positive_rate=(
                sum(r["checker_said_valid"] for r in positives) / len(positives)
                if positives
                else 0.0
            ),
            true_negative_rate=(
                sum(not r["checker_said_valid"] for r in negatives) / len(negatives)
                if negatives
                else 0.0
            ),
        ),
        rows,
    )
