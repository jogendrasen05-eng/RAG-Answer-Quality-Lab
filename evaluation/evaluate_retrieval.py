"""Phase 8: Document-level retrieval evaluation metrics (Hit@K, MRR, latency)."""

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from src.config import DEFAULT_EVAL_TOP_K, DEFAULT_SIMILARITY_THRESHOLD, TEST_QUESTIONS_PATH


def load_test_questions(
    questions_path: Path = TEST_QUESTIONS_PATH,
) -> list[dict[str, Any]]:
    """Load evaluation questions from a JSON file."""
    if not questions_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {questions_path}")
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {questions_path}")
    return data


def deduplicate_sources_preserve_order(retrieved_sources: list[str]) -> list[str]:
    """Return unique source filenames in order of first retrieval appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for src in retrieved_sources:
        if src and src not in seen:
            seen.add(src)
            ordered.append(src)
    return ordered


def compute_hit_at_k(
    retrieved_sources: list[str],
    expected_sources: list[str],
    k: int,
) -> int:
    """Return 1 if any expected source document appears in the top-k results, else 0.

    Uses document-level matching across the top-k retrieved chunks. Duplicate
    chunks from the same document never inflate a query above 1.
    """
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    if not expected_sources or not retrieved_sources:
        return 0
    expected_set = set(expected_sources)
    top_slice = retrieved_sources[:k]
    return 1 if any(src in expected_set for src in top_slice) else 0


def compute_reciprocal_rank(
    retrieved_sources: list[str],
    expected_sources: list[str],
) -> float:
    """Return 1 / rank of the first expected source document, or 0.0 if absent."""
    if not expected_sources or not retrieved_sources:
        return 0.0
    expected_set = set(expected_sources)
    for rank_idx, src in enumerate(retrieved_sources, start=1):
        if src in expected_set:
            return round(1.0 / rank_idx, 6)
    return 0.0


def evaluate_single_retrieval(
    question_record: dict[str, Any],
    retrieval_response: dict[str, Any],
    top_k: int,
) -> dict[str, Any]:
    """Compute retrieval metrics for a single test question and retriever output."""
    results = retrieval_response.get("results", [])
    retrieved_sources = [str(r.get("source_filename", "")) for r in results]
    unique_retrieved_sources = deduplicate_sources_preserve_order(retrieved_sources)
    similarity_scores = [round(float(r.get("similarity_score", 0.0)), 4) for r in results]
    retrieved_chunk_ids = [str(r.get("chunk_id", "")) for r in results]
    latency_ms = round(float(retrieval_response.get("latency_ms", 0.0)), 3)

    expected_sources = [str(s) for s in question_record.get("expected_source_documents", [])]
    answerable = bool(question_record.get("answerable", True))

    if answerable:
        hit_at_1 = compute_hit_at_k(retrieved_sources, expected_sources, 1)
        hit_at_3 = compute_hit_at_k(retrieved_sources, expected_sources, 3)
        hit_at_5 = compute_hit_at_k(retrieved_sources, expected_sources, 5)
        hit_at_k = compute_hit_at_k(retrieved_sources, expected_sources, top_k)
        rr = compute_reciprocal_rank(retrieved_sources, expected_sources)
    else:
        hit_at_1 = None
        hit_at_3 = None
        hit_at_5 = None
        hit_at_k = None
        rr = None

    return {
        "question_id": question_record["question_id"],
        "question": question_record["question"],
        "topic": question_record.get("topic", ""),
        "difficulty": question_record.get("difficulty", ""),
        "answerable": answerable,
        "expected_source_documents": expected_sources,
        "retrieved_source_documents": retrieved_sources,
        "unique_retrieved_documents": unique_retrieved_sources,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "similarity_scores": similarity_scores,
        "top_similarity_score": similarity_scores[0] if similarity_scores else None,
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "hit_at_5": hit_at_5,
        "hit_at_k": hit_at_k,
        "reciprocal_rank": rr,
        "retrieval_latency_ms": latency_ms,
    }


def _safe_mean(values: list[float]) -> float:
    """Compute arithmetic mean safely, returning 0.0 for an empty list."""
    return round(sum(values) / len(values), 4) if values else 0.0


def summarize_retrieval_results(
    records: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    """Aggregate Hit@1, Hit@3, Hit@5, Hit-Rate, MRR, and latency metrics.

    Unanswerable questions are excluded from standard Hit-Rate / MRR metrics
    and reported separately in ``unanswerable_summary``.
    """
    answerable_records = [
        r for r in records if r.get("answerable") is True and r.get("error") is None
    ]
    unanswerable_records = [
        r for r in records if r.get("answerable") is False and r.get("error") is None
    ]

    hit1_vals = [int(r["hit_at_1"]) for r in answerable_records if r.get("hit_at_1") is not None]
    hit3_vals = [int(r["hit_at_3"]) for r in answerable_records if r.get("hit_at_3") is not None]
    hit5_vals = [int(r["hit_at_5"]) for r in answerable_records if r.get("hit_at_5") is not None]
    hitk_vals = [int(r["hit_at_k"]) for r in answerable_records if r.get("hit_at_k") is not None]
    rr_vals = [
        float(r["reciprocal_rank"])
        for r in answerable_records
        if r.get("reciprocal_rank") is not None
    ]
    latencies = [
        float(r["retrieval_latency_ms"])
        for r in answerable_records
        if r.get("retrieval_latency_ms") is not None
    ]

    by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_difficulty: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in answerable_records:
        by_topic[str(rec.get("topic", "Unknown"))].append(rec)
        by_difficulty[str(rec.get("difficulty", "unknown"))].append(rec)

    topic_breakdown: dict[str, dict[str, Any]] = {}
    for topic in sorted(by_topic):
        grp = by_topic[topic]
        topic_breakdown[topic] = {
            "count": len(grp),
            "hit_at_1": _safe_mean([float(r["hit_at_1"]) for r in grp if r.get("hit_at_1") is not None]),
            "hit_at_3": _safe_mean([float(r["hit_at_3"]) for r in grp if r.get("hit_at_3") is not None]),
            "hit_at_5": _safe_mean([float(r["hit_at_5"]) for r in grp if r.get("hit_at_5") is not None]),
            "hit_rate": _safe_mean([float(r["hit_at_k"]) for r in grp if r.get("hit_at_k") is not None]),
            "mrr": _safe_mean(
                [float(r["reciprocal_rank"]) for r in grp if r.get("reciprocal_rank") is not None]
            ),
            "avg_latency_ms": _safe_mean(
                [float(r["retrieval_latency_ms"]) for r in grp if r.get("retrieval_latency_ms") is not None]
            ),
        }

    difficulty_breakdown: dict[str, dict[str, Any]] = {}
    for diff in sorted(by_difficulty):
        grp = by_difficulty[diff]
        difficulty_breakdown[diff] = {
            "count": len(grp),
            "hit_at_1": _safe_mean([float(r["hit_at_1"]) for r in grp if r.get("hit_at_1") is not None]),
            "hit_at_3": _safe_mean([float(r["hit_at_3"]) for r in grp if r.get("hit_at_3") is not None]),
            "hit_at_5": _safe_mean([float(r["hit_at_5"]) for r in grp if r.get("hit_at_5") is not None]),
            "hit_rate": _safe_mean([float(r["hit_at_k"]) for r in grp if r.get("hit_at_k") is not None]),
            "mrr": _safe_mean(
                [float(r["reciprocal_rank"]) for r in grp if r.get("reciprocal_rank") is not None]
            ),
        }

    unans_top_sims = [
        float(r["top_similarity_score"])
        for r in unanswerable_records
        if r.get("top_similarity_score") is not None
    ]
    unans_latencies = [
        float(r["retrieval_latency_ms"])
        for r in unanswerable_records
        if r.get("retrieval_latency_ms") is not None
    ]

    return {
        "top_k": top_k,
        "total_questions": len(records),
        "answerable_evaluated": len(answerable_records),
        "unanswerable_separated": len(unanswerable_records),
        "successful_queries": sum(hitk_vals),
        "hit_at_1": _safe_mean([float(v) for v in hit1_vals]),
        "hit_at_3": _safe_mean([float(v) for v in hit3_vals]),
        "hit_at_5": _safe_mean([float(v) for v in hit5_vals]),
        "hit_rate": _safe_mean([float(v) for v in hitk_vals]),
        "mrr": _safe_mean(rr_vals),
        "avg_retrieval_latency_ms": _safe_mean(latencies),
        "min_retrieval_latency_ms": round(min(latencies), 3) if latencies else 0.0,
        "max_retrieval_latency_ms": round(max(latencies), 3) if latencies else 0.0,
        "topic_breakdown": topic_breakdown,
        "difficulty_breakdown": difficulty_breakdown,
        "unanswerable_summary": {
            "count": len(unanswerable_records),
            "avg_top_similarity_score": _safe_mean(unans_top_sims),
            "max_top_similarity_score": round(max(unans_top_sims), 4) if unans_top_sims else None,
            "avg_retrieval_latency_ms": _safe_mean(unans_latencies),
        },
    }


def evaluate_retrieval_dataset(
    retriever: Any,
    questions: list[dict[str, Any]],
    top_k: int = DEFAULT_EVAL_TOP_K,
    similarity_threshold: float | None = DEFAULT_SIMILARITY_THRESHOLD,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run retrieval across the evaluation dataset and compute aggregate metrics."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k!r}.")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive or None, got {limit!r}.")

    subset = questions[:limit] if limit is not None else questions
    per_question: list[dict[str, Any]] = []

    for q_rec in subset:
        retrieval_resp = retriever.retrieve(
            query=q_rec["question"],
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        per_question.append(
            evaluate_single_retrieval(
                question_record=q_rec,
                retrieval_response=retrieval_resp,
                top_k=top_k,
            )
        )

    summary = summarize_retrieval_results(per_question, top_k=top_k)
    return {"summary": summary, "results": per_question}


def compare_top_k_retrieval(
    retriever: Any,
    questions: list[dict[str, Any]],
    top_k_values: tuple[int, ...] = (1, 3, 5),
    similarity_threshold: float | None = DEFAULT_SIMILARITY_THRESHOLD,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Compare retrieval Hit-Rate, MRR, and latency across multiple Top-K settings."""
    comparisons: list[dict[str, Any]] = []
    for k in top_k_values:
        eval_out = evaluate_retrieval_dataset(
            retriever=retriever,
            questions=questions,
            top_k=k,
            similarity_threshold=similarity_threshold,
            limit=limit,
        )
        comparisons.append(eval_out["summary"])
    return comparisons
