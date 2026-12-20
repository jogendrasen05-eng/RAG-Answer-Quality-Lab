"""Unit tests for Phase 8 retrieval evaluation metrics."""

from evaluation.evaluate_retrieval import (
    compare_top_k_retrieval,
    compute_hit_at_k,
    compute_reciprocal_rank,
    evaluate_retrieval_dataset,
    evaluate_single_retrieval,
    summarize_retrieval_results,
)


class _FakeRetriever:
    """Deterministic fake retriever for unit testing evaluation metrics."""

    def __init__(self, responses: dict[str, dict]) -> None:
        self._responses = responses
        self.model_name = "fake-embedding-model"

    def retrieve(self, query: str, top_k: int = 5, similarity_threshold=None) -> dict:
        base = self._responses[query]
        return {
            "query": query,
            "top_k": top_k,
            "latency_ms": base["latency_ms"],
            "results": base["results"][:top_k],
        }


def test_hit_at_k_and_mrr_calculations() -> None:
    """Verify Hit@1, Hit@3, Hit@5, and Reciprocal Rank on normal and missing matches."""
    expected = ["doc_target.pdf"]
    assert compute_hit_at_k(["doc_target.pdf", "other.txt"], expected, 1) == 1
    assert compute_reciprocal_rank(["doc_target.pdf", "other.txt"], expected) == 1.0

    # Target appears at rank 3
    ranked = ["a.txt", "b.txt", "doc_target.pdf", "c.txt"]
    assert compute_hit_at_k(ranked, expected, 1) == 0
    assert compute_hit_at_k(ranked, expected, 3) == 1
    assert compute_hit_at_k(ranked, expected, 5) == 1
    assert abs(compute_reciprocal_rank(ranked, expected) - (1.0 / 3.0)) < 1e-5

    # Missing relevant document
    missed = ["a.txt", "b.txt", "c.txt", "d.txt", "e.txt"]
    assert compute_hit_at_k(missed, expected, 5) == 0
    assert compute_reciprocal_rank(missed, expected) == 0.0


def test_duplicate_retrieved_sources_do_not_inflate_metrics() -> None:
    """Verify duplicate chunks from the same document behave cleanly."""
    expected = ["target.pdf"]

    # Multiple chunks from target doc at ranks 1 & 2 should count once (Hit=1, RR=1.0)
    dup_hit = ["target.pdf", "target.pdf", "other.txt"]
    assert compute_hit_at_k(dup_hit, expected, 1) == 1
    assert compute_hit_at_k(dup_hit, expected, 3) == 1
    assert compute_reciprocal_rank(dup_hit, expected) == 1.0

    # Duplicate irrelevant chunks at ranks 1 & 2 push target doc to chunk rank 3
    dup_miss_first = ["noise.txt", "noise.txt", "target.pdf"]
    assert compute_hit_at_k(dup_miss_first, expected, 1) == 0
    assert compute_hit_at_k(dup_miss_first, expected, 3) == 1
    assert abs(compute_reciprocal_rank(dup_miss_first, expected) - (1.0 / 3.0)) < 1e-5


def test_unanswerable_questions_excluded_from_standard_hit_rate() -> None:
    """Unanswerable records must be excluded from Hit-Rate / MRR and reported separately."""
    q_ans_1 = {
        "question_id": "Q1",
        "question": "What is overfitting?",
        "topic": "Overfitting",
        "difficulty": "easy",
        "expected_source_documents": ["overfitting.txt"],
        "answerable": True,
    }
    q_ans_2 = {
        "question_id": "Q2",
        "question": "What is SVM?",
        "topic": "SVM",
        "difficulty": "medium",
        "expected_source_documents": ["svm.pdf"],
        "answerable": True,
    }
    q_unans = {
        "question_id": "Q3",
        "question": "What is quantum error correction?",
        "topic": "Out of Scope",
        "difficulty": "hard",
        "expected_source_documents": [],
        "answerable": False,
    }

    r1 = evaluate_single_retrieval(
        q_ans_1,
        {
            "latency_ms": 10.0,
            "results": [
                {"source_filename": "overfitting.txt", "chunk_id": "c1", "similarity_score": 0.9}
            ],
        },
        top_k=5,
    )
    r2 = evaluate_single_retrieval(
        q_ans_2,
        {
            "latency_ms": 20.0,
            "results": [
                {"source_filename": "other.txt", "chunk_id": "c2", "similarity_score": 0.4},
                {"source_filename": "svm.pdf", "chunk_id": "c3", "similarity_score": 0.35},
            ],
        },
        top_k=5,
    )
    r3 = evaluate_single_retrieval(
        q_unans,
        {
            "latency_ms": 15.0,
            "results": [
                {"source_filename": "other.txt", "chunk_id": "c4", "similarity_score": 0.2}
            ],
        },
        top_k=5,
    )

    assert r3["hit_at_1"] is None
    assert r3["reciprocal_rank"] is None

    summary = summarize_retrieval_results([r1, r2, r3], top_k=5)
    assert summary["answerable_evaluated"] == 2
    assert summary["unanswerable_separated"] == 1
    assert summary["hit_at_1"] == 0.5
    assert summary["hit_at_3"] == 1.0
    assert summary["hit_rate"] == 1.0
    assert summary["mrr"] == 0.75
    assert summary["avg_retrieval_latency_ms"] == 15.0
    assert summary["unanswerable_summary"]["count"] == 1
    assert summary["unanswerable_summary"]["avg_top_similarity_score"] == 0.2


def test_compare_top_k_retrieval() -> None:
    """Verify Top-K comparison returns summaries for K=1, 3, and 5."""
    questions = [
        {
            "question_id": "Q1",
            "question": "q1",
            "topic": "T1",
            "difficulty": "easy",
            "expected_source_documents": ["target.pdf"],
            "answerable": True,
        }
    ]
    retriever = _FakeRetriever(
        {
            "q1": {
                "latency_ms": 12.0,
                "results": [
                    {"source_filename": "d1.txt", "chunk_id": "1", "similarity_score": 0.7},
                    {"source_filename": "d2.txt", "chunk_id": "2", "similarity_score": 0.6},
                    {"source_filename": "target.pdf", "chunk_id": "3", "similarity_score": 0.5},
                    {"source_filename": "d4.txt", "chunk_id": "4", "similarity_score": 0.4},
                    {"source_filename": "d5.txt", "chunk_id": "5", "similarity_score": 0.3},
                ],
            }
        }
    )

    single = evaluate_retrieval_dataset(retriever, questions, top_k=5)
    assert single["summary"]["hit_at_3"] == 1.0

    comp = compare_top_k_retrieval(retriever, questions, top_k_values=(1, 3, 5))
    assert [c["top_k"] for c in comp] == [1, 3, 5]
    assert comp[0]["hit_rate"] == 0.0
    assert comp[1]["hit_rate"] == 1.0
    assert comp[2]["hit_rate"] == 1.0
