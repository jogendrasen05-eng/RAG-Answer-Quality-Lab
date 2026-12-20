"""Unit tests for Phase 8 evaluation runner, CSV/JSON export, and resume."""

import csv
import json
from pathlib import Path

from evaluation.evaluate_faithfulness import FaithfulnessEvaluator
from evaluation.run_evaluation import CSV_COLUMNS, run_evaluation
from src.config import INSUFFICIENT_CONTEXT_MESSAGE
from src.llm_client import LLMGenerationError
from src.rag_pipeline import RAGPipeline


class _StubRetriever:
    def __init__(self) -> None:
        self.model_name = "stub-minilm"
        self.queries_seen: list[str] = []

    def retrieve(self, query: str, top_k: int = 5, similarity_threshold=None) -> dict:
        self.queries_seen.append(query)
        if "quantum" in query.lower():
            return {
                "query": query,
                "top_k": top_k,
                "latency_ms": 8.0,
                "results": [
                    {
                        "rank": 1,
                        "chunk_id": "doc01_chunk000",
                        "document_id": "doc_01",
                        "source_filename": "google_intro_what_is_ml.txt",
                        "topic": "ML",
                        "similarity_score": 0.21,
                        "chunk_text": "Machine learning trains models on data.",
                    }
                ],
            }
        return {
            "query": query,
            "top_k": top_k,
            "latency_ms": 10.0,
            "results": [
                {
                    "rank": 1,
                    "chunk_id": "doc02_chunk000",
                    "document_id": "doc_02",
                    "source_filename": "google_intro_supervised_learning.txt",
                    "topic": "Supervised Learning",
                    "similarity_score": 0.85,
                    "chunk_text": "Supervised learning uses labeled examples with features and labels.",
                }
            ],
        }


class _StubLLM:
    def __init__(self, responses_by_substr: list[tuple[str, str]], fail_on: str | None = None) -> None:
        self.model_name = "mock-gemini-2.5-flash"
        self._responses = responses_by_substr
        self._fail_on = fail_on
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> dict:
        self.calls += 1
        if self._fail_on and self._fail_on in user_prompt:
            raise LLMGenerationError("Simulated timeout error")
        for key, val in self._responses:
            if key in user_prompt:
                return {"text": val, "model_name": self.model_name, "latency_seconds": 0.1}
        return {"text": INSUFFICIENT_CONTEXT_MESSAGE, "model_name": self.model_name, "latency_seconds": 0.1}


def _write_sample_questions(path: Path) -> None:
    data = [
        {
            "question_id": "Q001",
            "question": "What is supervised learning?",
            "topic": "Supervised Learning",
            "difficulty": "easy",
            "expected_source_documents": ["google_intro_supervised_learning.txt"],
            "reference_answer": "Supervised learning uses labeled examples.",
            "answerable": True,
        },
        {
            "question_id": "Q002",
            "question": "How does quantum teleportation stabilize qubits?",
            "topic": "Unanswerable / Out of Scope",
            "difficulty": "hard",
            "expected_source_documents": [],
            "reference_answer": "",
            "answerable": False,
        },
    ]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_retrieval_mode_exports_non_overwriting_json_and_csv(tmp_path: Path) -> None:
    """Two separate retrieval runs must create distinct JSON/CSV files with all columns."""
    q_path = tmp_path / "questions.json"
    _write_sample_questions(q_path)
    results_dir = tmp_path / "results"
    retriever = _StubRetriever()

    run1 = run_evaluation(
        mode="retrieval",
        top_k=5,
        questions_path=q_path,
        results_dir=results_dir,
        retriever=retriever,
    )
    run2 = run_evaluation(
        mode="retrieval",
        top_k=3,
        questions_path=q_path,
        results_dir=results_dir,
        retriever=retriever,
    )

    assert run1["run_config"]["run_id"] != run2["run_config"]["run_id"]
    json1 = Path(run1["artifacts"]["json_path"])
    csv1 = Path(run1["artifacts"]["csv_path"])
    json2 = Path(run2["artifacts"]["json_path"])
    assert json1.exists() and csv1.exists() and json2.exists()

    with csv1.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)
        assert len(rows) == 2
        assert rows[0]["hit_at_1"] == "1"
        assert rows[1]["hit_at_1"] == ""  # unanswerable excluded from retrieval metrics


def test_full_mode_handles_api_failure_and_supports_resume(tmp_path: Path) -> None:
    """Verify full RAG evaluation handles per-question API failures and resumes cleanly."""
    q_path = tmp_path / "questions.json"
    _write_sample_questions(q_path)
    results_dir = tmp_path / "results"
    retriever = _StubRetriever()

    gen_llm_fail = _StubLLM(
        responses_by_substr=[("quantum", INSUFFICIENT_CONTEXT_MESSAGE)],
        fail_on="What is supervised learning?",
    )
    eval_llm = _StubLLM(
        responses_by_substr=[
            (
                "Supervised learning uses labeled examples",
                '{"claims": [{"claim": "Supervised learning uses labeled examples.", "verdict": "supported", "reason": "In S1"}]}',
            )
        ]
    )

    pipeline_fail = RAGPipeline(retriever=retriever, llm_client=gen_llm_fail)
    evaluator = FaithfulnessEvaluator(llm_client=eval_llm)

    partial = run_evaluation(
        mode="full",
        top_k=5,
        questions_path=q_path,
        results_dir=results_dir,
        rag_pipeline=pipeline_fail,
        faithfulness_evaluator=evaluator,
    )
    assert partial["error_count"] == 1
    assert partial["results"][0]["error"] is not None
    assert partial["results"][1]["error"] is None
    assert partial["results"][1]["refused_correctly"] is True

    # Resume using working generator LLM; Q002 already succeeded so it should NOT be re-called
    checkpoint_path = Path(partial["artifacts"]["json_path"])
    gen_llm_ok = _StubLLM(
        responses_by_substr=[
            ("supervised learning", "Supervised learning uses labeled examples [S1]."),
        ]
    )
    pipeline_ok = RAGPipeline(retriever=retriever, llm_client=gen_llm_ok)

    resumed = run_evaluation(
        mode="full",
        top_k=5,
        questions_path=q_path,
        results_dir=results_dir,
        rag_pipeline=pipeline_ok,
        faithfulness_evaluator=evaluator,
        resume_path=checkpoint_path,
    )

    assert resumed["error_count"] == 0
    assert gen_llm_ok.calls == 1  # Only Q001 was retried; Q002 reused from checkpoint
    assert resumed["retrieval_metrics"]["hit_at_1"] == 1.0
    assert resumed["faithfulness_metrics"]["average_faithfulness_score"] == 1.0
    assert resumed["faithfulness_metrics"]["unanswerable_metrics"]["refusal_accuracy"] == 1.0
