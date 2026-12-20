"""Unit tests for Phase 8 answer faithfulness and unanswerable evaluation."""

from evaluation.evaluate_faithfulness import (
    FAITHFULNESS_EVALUATOR_SYSTEM_PROMPT,
    FaithfulnessEvaluator,
    compute_faithfulness_metrics,
    evaluate_unanswerable_response,
    parse_evaluator_claims,
    summarize_faithfulness_results,
)
from src.config import INSUFFICIENT_CONTEXT_MESSAGE
from src.llm_client import LLMGenerationError
from src.rag_pipeline import GROUNDED_SYSTEM_PROMPT


class _FakeEvalLLM:
    """Mock LLM evaluator returning scripted responses or raising errors."""

    def __init__(self, responses: list[str] | None = None, error: Exception | None = None) -> None:
        self._responses = list(responses or [])
        self._error = error
        self.model_name = "mock-eval-gemini"
        self.calls: list[dict[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> dict:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if self._error is not None:
            raise self._error
        text = self._responses.pop(0) if self._responses else '{"claims": []}'
        return {"text": text, "model_name": self.model_name, "latency_seconds": 0.12}


def test_evaluator_prompt_is_separate_from_rag_generator_prompt() -> None:
    """Faithfulness auditor prompt must stay separate from generation prompt."""
    assert FAITHFULNESS_EVALUATOR_SYSTEM_PROMPT != GROUNDED_SYSTEM_PROMPT


def test_faithfulness_scoring_with_supported_unsupported_uncertain() -> None:
    """Verify claim classification parsing and Supported / Total formula."""
    raw = """```json
    {
      "claims": [
        {"claim": "Supervised learning uses labeled data.", "verdict": "supported", "reason": "In S1"},
        {"claim": "It always requires 1 million rows.", "verdict": "unsupported", "reason": "Not in context"},
        {"claim": "Labels may be noisy in practice.", "verdict": "uncertain", "reason": "Only hinted"},
        {"claim": "Decision trees split features.", "verdict": "supported", "reason": "In S2"}
      ]
    }
    ```"""
    claims = parse_evaluator_claims(raw)
    assert len(claims) == 4

    metrics = compute_faithfulness_metrics(claims)
    assert metrics["applicable"] is True
    assert metrics["supported_claims"] == 2
    assert metrics["unsupported_claims"] == 1
    assert metrics["uncertain_claims"] == 1
    assert metrics["total_factual_claims"] == 4
    # Uncertain stays in denominator, lowering strict score to 2/4 = 0.5
    assert metrics["faithfulness_score"] == 0.5


def test_empty_and_refusal_answers_are_not_applicable() -> None:
    """Answers with 0 factual claims must return applicable=False, faithfulness_score=None."""
    llm = _FakeEvalLLM(responses=['{"claims": []}'])
    evaluator = FaithfulnessEvaluator(llm_client=llm)

    empty_res = evaluator.evaluate("What is ML?", "   ", "[S1] Machine learning text.")
    assert empty_res["applicable"] is False
    assert empty_res["faithfulness_score"] is None
    assert len(llm.calls) == 0

    refusal_res = evaluator.evaluate("What is quantum?", INSUFFICIENT_CONTEXT_MESSAGE, "[S1] ML text")
    assert refusal_res["applicable"] is False
    assert refusal_res["faithfulness_score"] is None
    assert len(llm.calls) == 0

    no_claims_res = evaluator.evaluate("What is ML?", "Here is a brief note.", "[S1] ML text.")
    assert no_claims_res["applicable"] is False
    assert no_claims_res["faithfulness_score"] is None
    assert len(llm.calls) == 1


def test_api_failure_handled_gracefully() -> None:
    """LLMGenerationError during evaluation must populate error field without crashing."""
    llm = _FakeEvalLLM(error=LLMGenerationError("Rate limit exceeded"))
    evaluator = FaithfulnessEvaluator(llm_client=llm)

    res = evaluator.evaluate("What is ML?", "ML learns from data.", "[S1] ML learns from data.")
    assert res["faithfulness_score"] is None
    assert "Rate limit exceeded" in res["error"]


def test_unanswerable_evaluation_refusal_unsupported_and_invented_sources() -> None:
    """Test refusal accuracy, unsupported claims detection, and invented source flags."""
    sources = [{"citation_id": "S1", "source_filename": "google_intro_what_is_ml.txt"}]

    good_refusal = evaluate_unanswerable_response(
        INSUFFICIENT_CONTEXT_MESSAGE,
        sources=sources,
        faithfulness_result={"unsupported_claims": 0, "total_factual_claims": 0},
    )
    assert good_refusal["refused_correctly"] is True
    assert good_refusal["generated_unsupported_claims"] is False
    assert good_refusal["invented_sources"] is False

    bad_hallucinated = evaluate_unanswerable_response(
        "Transformers in Solidity optimize gas fees [S4] per invented_paper.pdf.",
        sources=sources,
        faithfulness_result={"unsupported_claims": 2, "total_factual_claims": 2},
    )
    assert bad_hallucinated["refused_correctly"] is False
    assert bad_hallucinated["generated_unsupported_claims"] is True
    assert bad_hallucinated["invented_sources"] is True
    assert bad_hallucinated["invalid_citation_ids"] == ["S4"]
    assert bad_hallucinated["invented_filenames"] == ["invented_paper.pdf"]

    summary = summarize_faithfulness_results(
        [
            {
                "answerable": True,
                "faithfulness_score": 1.0,
                "supported_claims": 2,
                "unsupported_claims": 0,
                "uncertain_claims": 0,
                "generation_latency_s": 1.0,
                "evaluation_latency_s": 0.5,
                "error": None,
            },
            {
                "answerable": False,
                "refused_correctly": True,
                "generated_unsupported_claims": False,
                "invented_sources": False,
                "error": None,
            },
            {
                "answerable": False,
                "refused_correctly": False,
                "generated_unsupported_claims": True,
                "invented_sources": True,
                "error": None,
            },
        ]
    )
    assert summary["average_faithfulness_score"] == 1.0
    assert summary["unanswerable_metrics"]["refusal_accuracy"] == 0.5
    assert summary["unanswerable_metrics"]["unsupported_answer_rate"] == 0.5
    assert summary["unanswerable_metrics"]["invented_sources_rate"] == 0.5
