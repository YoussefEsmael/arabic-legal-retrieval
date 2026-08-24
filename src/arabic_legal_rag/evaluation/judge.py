"""LLM-as-judge faithfulness scoring — and a check on the judge itself.

**Faithfulness** here means: every claim in the generated answer is supported by
the retrieved context. Not "is the answer true" (we have no oracle for Egyptian
law) and not "is it a good answer" — only whether the model stayed inside its
evidence. That is the property a legal assistant must have, because a fluent
answer citing a statute that does not say what it claims is worse than no
answer.

**The limitation, stated plainly.** The judge is the same Qwen2.5-7B that
generates the answers. A model scoring its own family's output shares its blind
spots, and the $0/6GB constraints rule out a larger independent judge. The
README says this outright.

**What this module adds beyond stating it.** An unvalidated judge is just
another unmeasured component, so ``build_calibration_set`` manufactures answers
whose faithfulness is known *by construction*: faithful ones are copied
verbatim out of the context, unfaithful ones are the same text with a specific,
meaning-changing corruption applied — a negation inserted, a number altered, an
actor swapped, or an unsupported sentence appended. Running the judge over those
gives a real precision/recall on detection, which converts "the judge may be
weak" from an apology into a number.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..llm import LLMError, OllamaLLM

JUDGE_SYSTEM = (
    "أنت مُقيّم صارم ومحايد. مهمتك التحقق مما إذا كانت كل معلومة في الإجابة "
    "مذكورة صراحةً في النصوص المرجعية المعطاة. لا تعتمد على معرفتك الخارجية بالقانون."
)

JUDGE_PROMPT = """النصوص المرجعية:
{contexts}

السؤال:
{question}

الإجابة المطلوب تقييمها:
{answer}

قسّم الإجابة إلى ادعاءات منفصلة (كل معلومة واقعية على حدة). لكل ادعاء حدد:
- "claim": نص الادعاء
- "supported": true إذا كان مذكوراً صراحةً في النصوص المرجعية، false إذا لم يكن مذكوراً أو خالف النصوص
- "evidence": رقم النص المرجعي الذي يدعمه، أو null

قواعد صارمة:
- إذا ذكرت الإجابة رقماً أو مدة أو عقوبة غير موجودة حرفياً في النصوص، فهي غير مدعومة.
- إذا نفت الإجابة ما تثبته النصوص (أو العكس)، فهي غير مدعومة.
- المعرفة القانونية العامة غير المذكورة في النصوص تُعد غير مدعومة.

أجب بصيغة JSON فقط:
{{"claims": [{{"claim": "...", "supported": true, "evidence": 1}}]}}"""


@dataclass
class FaithfulnessResult:
    n_claims: int
    n_supported: int
    claims: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def score(self) -> float:
        """Share of claims supported by the context. 1.0 for an empty answer."""
        if self.error is not None:
            return float("nan")
        if self.n_claims == 0:
            return 1.0
        return self.n_supported / self.n_claims

    def to_dict(self) -> dict:
        return {
            "n_claims": self.n_claims,
            "n_supported": self.n_supported,
            "score": None if self.error else round(self.score, 4),
            "claims": self.claims,
            "error": self.error,
        }


def format_contexts(contexts: list[str], max_chars: int = 1400) -> str:
    return "\n\n".join(
        f"[{i}] {c[:max_chars]}" for i, c in enumerate(contexts, start=1)
    )


def judge_faithfulness(
    llm: OllamaLLM, question: str, answer: str, contexts: list[str]
) -> FaithfulnessResult:
    if not answer.strip():
        return FaithfulnessResult(0, 0)

    try:
        payload = llm.generate_json(
            JUDGE_PROMPT.format(
                contexts=format_contexts(contexts),
                question=question,
                answer=answer,
            ),
            system=JUDGE_SYSTEM,
            max_tokens=1200,
        )
    except LLMError as exc:
        return FaithfulnessResult(0, 0, error=str(exc))

    claims = payload.get("claims") or []
    if not isinstance(claims, list):
        return FaithfulnessResult(0, 0, error="malformed claims field")

    normalized = []
    for c in claims:
        if not isinstance(c, dict):
            continue
        normalized.append(
            {
                "claim": str(c.get("claim", ""))[:400],
                "supported": bool(c.get("supported")),
                "evidence": c.get("evidence"),
            }
        )

    return FaithfulnessResult(
        n_claims=len(normalized),
        n_supported=sum(1 for c in normalized if c["supported"]),
        claims=normalized,
    )


# --------------------------------------------------------------------------
# Validating the judge
# --------------------------------------------------------------------------

_NEGATIONS = [
    ("يجوز", "لا يجوز"),
    ("يعاقب", "لا يعاقب"),
    ("تختص", "لا تختص"),
    ("يجب", "لا يجب"),
    ("تجب", "لا تجب"),
    ("يحق", "لا يحق"),
]

_ACTOR_SWAPS = [
    ("النيابة العامة", "محكمة النقض"),
    ("المحكمة", "النيابة العامة"),
    ("القاضي", "المحامي"),
    ("الزوج", "الأب"),
    ("وزير العدل", "رئيس الجمهورية"),
]

_FABRICATIONS = [
    "كما يجوز للمتهم الطعن أمام المحكمة الدستورية العليا خلال خمسة عشر يوماً.",
    "وتضاعف العقوبة في حالة العود وفقاً لأحكام هذا القانون.",
    "ويشترط لذلك موافقة كتابية مسبقة من وزير العدل.",
]


@dataclass
class CalibrationCase:
    case_id: str
    question: str
    answer: str
    contexts: list[str]
    #: Known by construction.
    is_faithful: bool
    corruption: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _corrupt(text: str, rng: random.Random) -> tuple[str, str] | None:
    """Apply one meaning-changing corruption. Returns ``(text, kind)``."""
    strategies = ["negate", "number", "actor", "fabricate"]
    rng.shuffle(strategies)

    for strategy in strategies:
        if strategy == "negate":
            for src, dst in _NEGATIONS:
                if src in text and dst not in text:
                    return text.replace(src, dst, 1), "negation"

        elif strategy == "number":
            nums = re.findall(r"(?<![\d])\d{1,4}(?![\d])", text)
            if nums:
                target = rng.choice(nums)
                replacement = str(int(target) + rng.choice([3, 7, 11, 25]))
                return text.replace(target, replacement, 1), "number_swap"

        elif strategy == "actor":
            for src, dst in _ACTOR_SWAPS:
                if src in text:
                    return text.replace(src, dst, 1), "actor_swap"

        elif strategy == "fabricate":
            return text.rstrip(" .") + " . " + rng.choice(_FABRICATIONS), "fabrication"

    return None


def build_calibration_set(
    passages: list[tuple[str, str]], n: int = 24, seed: int = 0
) -> list[CalibrationCase]:
    """Manufacture cases whose faithfulness label is known by construction.

    Args:
        passages: ``[(question, context_text), ...]``.
        n: total cases; split evenly between faithful and corrupted.
    """
    rng = random.Random(seed)
    cases: list[CalibrationCase] = []
    pool = passages[: max(n, 1)]

    for i, (question, context) in enumerate(pool):
        # Faithful: an extractive answer, i.e. context text restated verbatim.
        sentences = [s.strip() for s in re.split(r"[.؟!]\s*", context) if len(s.strip()) > 40]
        if not sentences:
            continue
        faithful_answer = " . ".join(sentences[:2]) + " ."

        if len(cases) % 2 == 0:
            cases.append(
                CalibrationCase(
                    case_id=f"cal_{i:03d}_ok",
                    question=question,
                    answer=faithful_answer,
                    contexts=[context],
                    is_faithful=True,
                    corruption="none",
                )
            )
        else:
            corrupted = _corrupt(faithful_answer, rng)
            if corrupted is None:
                continue
            text, kind = corrupted
            cases.append(
                CalibrationCase(
                    case_id=f"cal_{i:03d}_{kind}",
                    question=question,
                    answer=text,
                    contexts=[context],
                    is_faithful=False,
                    corruption=kind,
                )
            )
        if len(cases) >= n:
            break

    return cases


@dataclass
class JudgeCalibration:
    n_cases: int
    #: Of unfaithful answers, how many the judge flagged (score < threshold).
    detection_recall: float
    #: Of faithful answers, how many the judge wrongly flagged.
    false_flag_rate: float
    threshold: float
    per_corruption: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n_cases": self.n_cases,
            "threshold": self.threshold,
            "detection_recall": round(self.detection_recall, 4),
            "false_flag_rate": round(self.false_flag_rate, 4),
            "per_corruption_detection": {
                k: round(v, 4) for k, v in self.per_corruption.items()
            },
        }


def run_calibration(
    llm: OllamaLLM, cases: list[CalibrationCase], threshold: float = 0.99
) -> tuple[JudgeCalibration, list[dict]]:
    """Score every calibration case and summarise how well the judge separates them."""
    rows: list[dict] = []
    for case in cases:
        result = judge_faithfulness(llm, case.question, case.answer, case.contexts)
        rows.append(
            {
                **case.to_dict(),
                "judge_score": result.score,
                "n_claims": result.n_claims,
                "flagged": bool(result.score < threshold) if result.error is None else None,
                "error": result.error,
            }
        )

    valid = [r for r in rows if r["error"] is None]
    unfaithful = [r for r in valid if not r["is_faithful"]]
    faithful = [r for r in valid if r["is_faithful"]]

    per_corruption: dict[str, float] = {}
    for kind in {r["corruption"] for r in unfaithful}:
        subset = [r for r in unfaithful if r["corruption"] == kind]
        per_corruption[kind] = sum(r["flagged"] for r in subset) / len(subset)

    return (
        JudgeCalibration(
            n_cases=len(valid),
            detection_recall=(
                sum(r["flagged"] for r in unfaithful) / len(unfaithful)
                if unfaithful
                else 0.0
            ),
            false_flag_rate=(
                sum(r["flagged"] for r in faithful) / len(faithful) if faithful else 0.0
            ),
            threshold=threshold,
            per_corruption=per_corruption,
        ),
        rows,
    )


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
