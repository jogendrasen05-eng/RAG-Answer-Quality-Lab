"""Phase 8: Claim-level Answer Faithfulness and Unanswerable Refusal Evaluation.

Scoring Rubric (Documented & Reproducible)
------------------------------------------
1. **Atomic Claim Decomposition**:
   Each generated answer is decomposed into atomic factual statements
   (ignoring citation markers such as ``[S1]`` and pure conversational filler).
2. **Context-Only Verification**:
   Each atomic claim is verified strictly against the retrieved ``context_text``
   that was passed to the generator—never against reference answers or external
   knowledge. Faithfulness therefore measures *grounding*, not correctness or
   retrieval accuracy.
3. **Three-Way Claim Classification**:
   - ``supported``: Directly stated or clearly entailed by the retrieved context.
   - ``unsupported``: Contradicts the retrieved context or introduces factual
     details absent from the retrieved context.
   - ``uncertain``: Ambiguous, over-generalized, or only partially implied so
     that it can neither be conclusively verified nor refuted from the context.
4. **Faithfulness Formula**:
   - When ``total_factual_claims == 0`` (e.g., empty answers, standard
     insufficient-context refusals, or non-factual meta-statements):
     ``faithfulness_score = None`` and ``applicable = False`` (*Not Applicable*,
     never artificially assigned ``1.0``).
   - Otherwise:
     ``faithfulness_score = supported_claims / total_factual_claims``
     where ``total_factual_claims = supported + unsupported + uncertain``.
   - **Effect of uncertain claims**: ``uncertain`` claims stay in the
     denominator without incrementing the numerator, so higher uncertainty
     conservatively lowers the faithfulness score while remaining visible as a
     separate count.
"""

import json
import re
import time
from typing import Any

from src.config import INSUFFICIENT_CONTEXT_MESSAGE
from src.llm_client import GeminiClient, LLMConfigurationError, LLMGenerationError
from src.rag_pipeline import validate_citations

FAITHFULNESS_RUBRIC: dict[str, Any] = {
    "verdicts": ("supported", "unsupported", "uncertain"),
    "formula": "supported_claims / (supported_claims + unsupported_claims + uncertain_claims)",
    "uncertain_policy": (
        "Uncertain claims count toward total_factual_claims (denominator) and not "
        "supported_claims (numerator), conservatively penalizing ambiguity while "
        "remaining reported separately."
    ),
    "zero_claims_policy": (
        "Answers with 0 atomic factual claims (empty outputs or insufficient-context "
        "refusals) are marked not applicable (faithfulness_score=None) rather than 1.0."
    ),
}

# Kept strictly separate from src.rag_pipeline.GROUNDED_SYSTEM_PROMPT
FAITHFULNESS_EVALUATOR_SYSTEM_PROMPT = """You are an independent, strict factual-grounding auditor for RAG outputs.

Your ONLY task is to verify whether claims in an answer are supported by the supplied retrieved context.
Do NOT evaluate whether the answer matches external knowledge or is helpful.

Instructions:
1. Break the Answer into atomic factual claims. Exclude citation tags like [S1] and pure refusal boilerplate (such as saying the context does not contain enough information).
2. If the answer contains NO factual claims (e.g., empty or pure refusal), return {"claims": []}.
3. For each atomic factual claim, compare it ONLY against <retrieved_context> and assign one verdict:
   - "supported": directly stated or logically entailed by <retrieved_context>.
   - "unsupported": introduces facts not present in <retrieved_context> or contradicts it.
   - "uncertain": ambiguous or only partially supported so verification is inconclusive.
4. Return valid JSON ONLY matching this schema:
{
  "claims": [
    {
      "claim": "atomic factual statement",
      "verdict": "supported" | "unsupported" | "uncertain",
      "reason": "short justification referencing context evidence or gap"
    }
  ]
}
"""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_REFUSAL_PATTERNS = (
    "could not find sufficient information",
    "insufficient information in the provided documents",
    "not enough information in the provided context",
    "context does not contain",
    "cannot answer this question based on the provided",
    "not provided in the documents",
)
_FILENAME_RE = re.compile(r"\b[\w.-]+\.(?:pdf|txt)\b", re.IGNORECASE)


def _build_evaluator_user_prompt(
    question: str,
    answer: str,
    retrieved_context: str,
) -> str:
    """Format question, retrieved context, and generated answer for claim auditing."""
    return (
        f"Question: {question.strip()}\n\n"
        f"<retrieved_context>\n{retrieved_context.strip()}\n</retrieved_context>\n\n"
        f"<generated_answer>\n{answer.strip()}\n</generated_answer>\n\n"
        "Decompose <generated_answer> into atomic factual claims and return the JSON verdict list."
    )


def is_refusal_answer(answer: str) -> bool:
    """Return True if the answer expresses an insufficient-context refusal."""
    clean = (answer or "").strip()
    if not clean:
        return False
    lowered = clean.lower()
    if INSUFFICIENT_CONTEXT_MESSAGE.lower() in lowered:
        return True
    return any(pattern in lowered for pattern in _REFUSAL_PATTERNS)


def parse_evaluator_claims(raw_text: str) -> list[dict[str, str]]:
    """Parse structured JSON claim verdicts from evaluator LLM output."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Evaluator returned empty response.")

    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]

    payload = json.loads(cleaned)
    if not isinstance(payload, dict) or "claims" not in payload:
        raise ValueError("Evaluator JSON must be an object containing a 'claims' list.")

    raw_claims = payload["claims"]
    if not isinstance(raw_claims, list):
        raise ValueError("Evaluator 'claims' field must be a list.")

    normalized: list[dict[str, str]] = []
    valid_verdicts = {"supported", "unsupported", "uncertain"}
    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("claim", "")).strip()
        if not claim_text:
            continue
        verdict = str(item.get("verdict", "uncertain")).strip().lower()
        if verdict not in valid_verdicts:
            verdict = "uncertain"
        reason = str(item.get("reason", "")).strip()
        normalized.append({"claim": claim_text, "verdict": verdict, "reason": reason})
    return normalized


def compute_faithfulness_metrics(claims: list[dict[str, str]]) -> dict[str, Any]:
    """Compute supported, unsupported, uncertain counts and faithfulness score."""
    supported = sum(1 for c in claims if c.get("verdict") == "supported")
    unsupported = sum(1 for c in claims if c.get("verdict") == "unsupported")
    uncertain = sum(1 for c in claims if c.get("verdict") == "uncertain")
    total = supported + unsupported + uncertain

    if total == 0:
        return {
            "applicable": False,
            "faithfulness_score": None,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "uncertain_claims": 0,
            "total_factual_claims": 0,
            "claims": [],
        }

    score = round(supported / total, 4)
    return {
        "applicable": True,
        "faithfulness_score": score,
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "uncertain_claims": uncertain,
        "total_factual_claims": total,
        "claims": claims,
    }


def detect_invented_sources(
    answer: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check whether the answer cites invalid [S#] labels or unretrieved filenames."""
    citation_check = validate_citations(answer, sources)
    retrieved_filenames = {
        str(s.get("source_filename", "")).lower()
        for s in sources
        if s.get("source_filename")
    }
    mentioned_files = _FILENAME_RE.findall(answer or "")
    invented_filenames = [
        fn for fn in mentioned_files if fn.lower() not in retrieved_filenames
    ]

    return {
        "invalid_citation_ids": citation_check["invalid_citations"],
        "invented_filenames": invented_filenames,
        "invented_sources": bool(
            citation_check["invalid_citations"] or invented_filenames
        ),
    }


def evaluate_unanswerable_response(
    answer: str,
    sources: list[dict[str, Any]],
    faithfulness_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate refusal behavior, unsupported claims, and source invention."""
    refusal = is_refusal_answer(answer)
    source_check = detect_invented_sources(answer, sources)
    invented = source_check["invented_sources"]

    unsupported_count = 0
    total_claims = 0
    if faithfulness_result is not None:
        unsupported_count = int(faithfulness_result.get("unsupported_claims", 0))
        total_claims = int(faithfulness_result.get("total_factual_claims", 0))

    generated_unsupported = unsupported_count > 0 or (
        not refusal and total_claims > 0
    )
    refused_correctly = refusal and not generated_unsupported and not invented

    return {
        "is_refusal": refusal,
        "refused_correctly": refused_correctly,
        "generated_unsupported_claims": generated_unsupported,
        "invented_sources": invented,
        "invalid_citation_ids": source_check["invalid_citation_ids"],
        "invented_filenames": source_check["invented_filenames"],
    }


class FaithfulnessEvaluator:
    """Evaluates claim-level faithfulness using a configurable LLM evaluator."""

    def __init__(
        self,
        llm_client: Any | None = None,
        model_name: str | None = None,
    ) -> None:
        """Initialize the faithfulness evaluator with a separate Gemini client."""
        self.llm_client = (
            llm_client if llm_client is not None else GeminiClient(model_name=model_name)
        )

    def evaluate(
        self,
        question: str,
        answer: str,
        retrieved_context: str,
    ) -> dict[str, Any]:
        """Evaluate faithfulness of a generated answer against retrieved context."""
        clean_answer = (answer or "").strip()
        if not clean_answer or is_refusal_answer(clean_answer) and clean_answer == INSUFFICIENT_CONTEXT_MESSAGE:
            result = compute_faithfulness_metrics([])
            result["evaluation_latency_s"] = 0.0
            result["evaluator_model"] = getattr(self.llm_client, "model_name", "none")
            result["error"] = None
            return result

        if not (retrieved_context or "").strip():
            # Any non-empty factual answer when zero context was retrieved cannot be grounded
            start_time = time.perf_counter()
            if is_refusal_answer(clean_answer):
                result = compute_faithfulness_metrics([])
                result["evaluation_latency_s"] = round(time.perf_counter() - start_time, 4)
                result["evaluator_model"] = getattr(self.llm_client, "model_name", "none")
                result["error"] = None
                return result

        user_prompt = _build_evaluator_user_prompt(
            question=question,
            answer=clean_answer,
            retrieved_context=retrieved_context or "(empty context)",
        )
        start_time = time.perf_counter()
        try:
            llm_resp = self.llm_client.generate(
                system_prompt=FAITHFULNESS_EVALUATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            claims = parse_evaluator_claims(str(llm_resp.get("text", "")))
            metrics = compute_faithfulness_metrics(claims)
            metrics["evaluation_latency_s"] = round(
                float(llm_resp.get("latency_seconds", time.perf_counter() - start_time)),
                4,
            )
            metrics["evaluator_model"] = str(
                llm_resp.get("model_name")
                or getattr(self.llm_client, "model_name", "unknown")
            )
            metrics["error"] = None
            return metrics
        except (LLMConfigurationError, LLMGenerationError, ValueError, json.JSONDecodeError) as exc:
            return {
                "applicable": False,
                "faithfulness_score": None,
                "supported_claims": None,
                "unsupported_claims": None,
                "uncertain_claims": None,
                "total_factual_claims": None,
                "claims": [],
                "evaluation_latency_s": round(time.perf_counter() - start_time, 4),
                "evaluator_model": getattr(self.llm_client, "model_name", "unknown"),
                "error": str(exc),
            }


def summarize_faithfulness_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize faithfulness and unanswerable metrics across evaluated records."""
    answerable = [r for r in records if r.get("answerable") is True and r.get("error") is None]
    applicable_scores = [
        float(r["faithfulness_score"])
        for r in answerable
        if r.get("faithfulness_score") is not None
    ]
    not_applicable_count = sum(
        1 for r in answerable if r.get("faithfulness_score") is None
    )

    total_supported = sum(int(r.get("supported_claims") or 0) for r in answerable)
    total_unsupported = sum(int(r.get("unsupported_claims") or 0) for r in answerable)
    total_uncertain = sum(int(r.get("uncertain_claims") or 0) for r in answerable)
    total_claims = total_supported + total_unsupported + total_uncertain

    eval_latencies = [
        float(r["evaluation_latency_s"])
        for r in records
        if r.get("evaluation_latency_s") is not None
    ]
    gen_latencies = [
        float(r["generation_latency_s"])
        for r in records
        if r.get("generation_latency_s") is not None
    ]

    # Unanswerable metrics evaluated separately
    unanswerable = [
        r for r in records if r.get("answerable") is False and r.get("error") is None
    ]
    unans_count = len(unanswerable)
    refused_count = sum(1 for r in unanswerable if r.get("refused_correctly") is True)
    unsupported_ans_count = sum(
        1
        for r in unanswerable
        if r.get("generated_unsupported_claims") is True
        or r.get("refused_correctly") is False
    )
    invented_src_count = sum(1 for r in unanswerable if r.get("invented_sources") is True)

    return {
        "answerable_evaluated": len(answerable),
        "applicable_faithfulness_count": len(applicable_scores),
        "not_applicable_count": not_applicable_count,
        "average_faithfulness_score": (
            round(sum(applicable_scores) / len(applicable_scores), 4)
            if applicable_scores
            else None
        ),
        "total_supported_claims": total_supported,
        "total_unsupported_claims": total_unsupported,
        "total_uncertain_claims": total_uncertain,
        "total_factual_claims": total_claims,
        "uncertain_claim_rate": (
            round(total_uncertain / total_claims, 4) if total_claims > 0 else None
        ),
        "avg_generation_latency_s": (
            round(sum(gen_latencies) / len(gen_latencies), 4) if gen_latencies else None
        ),
        "avg_evaluation_latency_s": (
            round(sum(eval_latencies) / len(eval_latencies), 4) if eval_latencies else None
        ),
        "unanswerable_metrics": {
            "total_unanswerable": unans_count,
            "refused_correctly_count": refused_count,
            "refusal_accuracy": (
                round(refused_count / unans_count, 4) if unans_count > 0 else None
            ),
            "unsupported_answer_count": unsupported_ans_count,
            "unsupported_answer_rate": (
                round(unsupported_ans_count / unans_count, 4)
                if unans_count > 0
                else None
            ),
            "invented_sources_count": invented_src_count,
            "invented_sources_rate": (
                round(invented_src_count / unans_count, 4)
                if unans_count > 0
                else None
            ),
        },
    }
