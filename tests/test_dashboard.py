"""Phase 9 unit tests for dashboard data loaders, filtering, missing states, and RAG integration."""

import json
from pathlib import Path

from app.dashboard_data import (
    NOT_EVALUATED_TEXT,
    classify_evaluation_status,
    filter_dataset_rows,
    filter_evaluation_rows,
    format_ratio_metric,
    load_dataset_explorer_rows,
    load_example_questions,
    load_latest_evaluation_run,
    load_overview_stats,
)
from evaluation.report_generator import build_evaluation_report_markdown
from src.llm_client import LLMGenerationError
from src.rag_pipeline import RAGPipeline


class _MockRetriever:
    def __init__(self) -> None:
        self.model_name = "mock-minilm"

    def retrieve(self, query: str, top_k: int = 3, similarity_threshold=None) -> dict:
        return {
            "query": query,
            "top_k": top_k,
            "latency_ms": 5.0,
            "results": [
                {
                    "rank": 1,
                    "chunk_id": "doc01_chunk000",
                    "document_id": "doc_01",
                    "source_filename": "cs229_supervised_learning_linear_regression.pdf",
                    "topic": "Supervised Learning",
                    "similarity_score": 0.82,
                    "chunk_text": "Supervised learning pairs inputs x with target outputs y.",
                }
            ][:top_k],
        }


class _MockLLM:
    def __init__(self, should_fail: bool = False) -> None:
        self.model_name = "mock-gemini"
        self._should_fail = should_fail

    def generate(self, system_prompt: str, user_prompt: str) -> dict:
        if self._should_fail:
            raise LLMGenerationError("Simulated network failure")
        return {
            "text": "Supervised learning maps inputs x to outputs y [S1].",
            "model_name": self.model_name,
            "latency_seconds": 0.05,
        }


def test_overview_handles_missing_vector_store_and_missing_evaluation(tmp_path: Path) -> None:
    """Dashboard must never fabricate metrics when vector index or results are absent."""
    stats = load_overview_stats(
        index_manifest_path=tmp_path / "missing_manifest.json",
        faiss_index_path=tmp_path / "missing.index",
        results_dir=tmp_path / "empty_results",
    )
    assert stats["total_documents"] == 24
    assert stats["pdf_documents"] == 12
    assert stats["txt_documents"] == 12
    assert stats["total_evaluation_questions"] == 55
    assert stats["vector_store_ready"] is False
    assert stats["total_vectors"] == 0
    assert stats["retrieval_hit_rate"] is None
    assert stats["average_faithfulness_score"] is None
    assert format_ratio_metric(stats["retrieval_hit_rate"]) == NOT_EVALUATED_TEXT
    assert format_ratio_metric(stats["average_faithfulness_score"]) == NOT_EVALUATED_TEXT


def test_overview_loads_real_evaluation_run_metrics(tmp_path: Path) -> None:
    """Verify load_overview_stats parses latest evaluation JSON accurately."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    run_file = results_dir / "run_20261219T000000Z_abc123.json"
    payload = {
        "run_config": {"run_id": "run_20261219T000000Z_abc123"},
        "retrieval_metrics": {"top_k": 5, "hit_rate": 0.92},
        "faithfulness_metrics": {"average_faithfulness_score": 0.875},
        "results": [],
    }
    run_file.write_text(json.dumps(payload), encoding="utf-8")

    path, loaded = load_latest_evaluation_run(results_dir)
    assert path == run_file
    assert loaded is not None

    stats = load_overview_stats(
        index_manifest_path=tmp_path / "missing_manifest.json",
        faiss_index_path=tmp_path / "missing.index",
        results_dir=results_dir,
    )
    assert stats["retrieval_hit_rate"] == 0.92
    assert stats["evaluation_top_k"] == 5
    assert stats["average_faithfulness_score"] == 0.875
    assert format_ratio_metric(stats["retrieval_hit_rate"]) == "0.920"


def test_dataset_explorer_loads_all_24_real_documents_and_filters() -> None:
    """Dataset explorer should load 24 processed documents and filter cleanly."""
    rows = load_dataset_explorer_rows()
    assert len(rows) == 24
    assert all(r["processing_status"] == "Processed" for r in rows)
    assert sum(r["chunk_count"] for r in rows) == 242

    pdfs = filter_dataset_rows(rows, format_filter="PDF")
    assert len(pdfs) == 12

    svm_docs = filter_dataset_rows(rows, search_query="support vector")
    assert any("cs229_support_vector_machines.pdf" == r["filename"] for r in svm_docs)

    topic_docs = filter_dataset_rows(rows, topic_filter="Cross Validation")
    assert len(topic_docs) >= 1


def test_evaluation_filtering_and_report_markdown_generation() -> None:
    """Test row classification, filters, and Markdown evaluation report formatting."""
    rows = [
        {"question_id": "Q1", "topic": "SVM", "difficulty": "easy", "answerable": True, "hit_at_k": 1, "hit_at_5": 1, "reciprocal_rank": 1.0, "retrieval_latency_ms": 5.0, "unique_retrieved_documents": ["svm.pdf"], "expected_source_documents": ["svm.pdf"], "top_similarity_score": 0.7, "error": None},
        {"question_id": "Q2", "topic": "Clustering", "difficulty": "hard", "answerable": True, "hit_at_k": 0, "hit_at_5": 0, "reciprocal_rank": 0.0, "retrieval_latency_ms": 6.0, "unique_retrieved_documents": ["other.pdf"], "expected_source_documents": ["kmeans.pdf"], "top_similarity_score": 0.3, "error": None},
        {"question_id": "Q3", "topic": "Out of Scope", "difficulty": "hard", "answerable": False, "hit_at_k": None, "error": None},
        {"question_id": "Q4", "topic": "SVM", "difficulty": "medium", "answerable": True, "hit_at_k": None, "error": "timeout"},
    ]

    assert classify_evaluation_status(rows[0]) == "Hit"
    assert classify_evaluation_status(rows[1]) == "Miss"
    assert classify_evaluation_status(rows[2]) == "Unanswerable"
    assert classify_evaluation_status(rows[3]) == "Error"

    assert len(filter_evaluation_rows(rows, status_filter="Miss")) == 1
    assert len(filter_evaluation_rows(rows, topic_filter="SVM")) == 2
    assert len(filter_evaluation_rows(rows, difficulty_filter="hard")) == 2

    sample_payload = {
        "run_config": {
            "run_id": "run_test",
            "timestamp_utc": "2026-12-19T00:00:00Z",
            "mode": "retrieval",
            "top_k": 5,
            "similarity_threshold": None,
            "embedding_model": "mock-model",
        },
        "retrieval_metrics": {
            "top_k": 5,
            "total_questions": 2,
            "answerable_evaluated": 2,
            "unanswerable_separated": 0,
            "successful_queries": 1,
            "hit_at_1": 0.5,
            "hit_at_3": 0.5,
            "hit_at_5": 0.5,
            "hit_rate": 0.5,
            "mrr": 0.5,
            "avg_retrieval_latency_ms": 5.5,
            "min_retrieval_latency_ms": 5.0,
            "max_retrieval_latency_ms": 6.0,
            "topic_breakdown": {},
            "difficulty_breakdown": {},
            "unanswerable_summary": {
                "count": 0,
                "avg_top_similarity_score": 0.0,
                "max_top_similarity_score": None,
                "avg_retrieval_latency_ms": 0.0,
            },
        },
        "faithfulness_metrics": None,
        "error_count": 0,
        "results": rows[:2],
    }
    md = build_evaluation_report_markdown(sample_payload)
    assert "Hit@1 | 0.5000" in md
    assert "Q2" in md


def test_dashboard_rag_integration_and_error_handling() -> None:
    """Verify RAGPipeline & example questions used by Ask AI handle success and errors."""
    examples = load_example_questions(limit=6)
    assert len(examples) == 6

    pipeline_ok = RAGPipeline(retriever=_MockRetriever(), llm_client=_MockLLM(should_fail=False))
    res = pipeline_ok.answer_question("What is supervised learning?", top_k=3)
    assert res["sources"][0]["citation_id"] == "S1"
    assert "[S1]" in res["answer"]

    pipeline_err = RAGPipeline(retriever=_MockRetriever(), llm_client=_MockLLM(should_fail=True))
    try:
        pipeline_err.answer_question("What is supervised learning?", top_k=3)
        raise AssertionError("Expected LLMGenerationError")
    except LLMGenerationError as exc:
        assert "Simulated network failure" in str(exc)


def test_streamlit_app_compiles_cleanly() -> None:
    """Ensure app/streamlit_app.py parses without syntax errors."""
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")
    compile(source, str(app_path), "exec")
