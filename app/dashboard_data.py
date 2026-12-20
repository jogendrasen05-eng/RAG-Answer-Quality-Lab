"""Phase 9: Pure-Python data loading, formatting, and filtering for Streamlit UI."""

from collections import Counter
import csv
import json
import os
from pathlib import Path
from typing import Any

from src.config import (
    CHUNKS_PATH,
    DEFAULT_GEMINI_MODEL,
    EMBEDDING_MODEL_NAME,
    EVALUATION_RESULTS_DIR,
    EXTRACTION_SUMMARY_PATH,
    FAISS_INDEX_PATH,
    INDEX_MANIFEST_PATH,
    METADATA_CSV_PATH,
    TEST_QUESTIONS_PATH,
)
from src.llm_client import LLMConfigurationError, load_gemini_config

NOT_EVALUATED_TEXT = "Not evaluated yet"


def _read_json_safe(path: Path) -> Any | None:
    """Load JSON cleanly or return None when missing/invalid."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def is_gemini_configured() -> tuple[bool, str]:
    """Check safely whether GEMINI_API_KEY is configured without returning the secret."""
    try:
        _, model = load_gemini_config()
        return True, model
    except LLMConfigurationError:
        model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        return False, model


def format_ratio_metric(value: float | None, precision: int = 3) -> str:
    """Format a [0, 1] metric or return 'Not evaluated yet'."""
    if value is None:
        return NOT_EVALUATED_TEXT
    return f"{value:.{precision}f}"


def list_evaluation_runs(
    results_dir: Path = EVALUATION_RESULTS_DIR,
) -> list[Path]:
    """Return Phase 8 run JSON files ordered newest-first."""
    if not results_dir.exists():
        return []
    runs = [
        p
        for p in results_dir.glob("run_*.json")
        if p.is_file() and p.stat().st_size > 0
    ]
    return sorted(runs, key=lambda p: p.name, reverse=True)


def load_evaluation_run(run_json_path: Path) -> dict[str, Any] | None:
    """Load a specific evaluation run JSON payload."""
    data = _read_json_safe(run_json_path)
    return data if isinstance(data, dict) else None


def load_latest_evaluation_run(
    results_dir: Path = EVALUATION_RESULTS_DIR,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Load the latest available evaluation run JSON, preferring full runs with metrics."""
    runs = list_evaluation_runs(results_dir)
    if not runs:
        return None, None

    # Prefer the newest valid run that includes faithfulness metrics if any exists;
    # otherwise fall back to the newest retrieval run.
    fallback_path: Path | None = None
    fallback_data: dict[str, Any] | None = None
    for path in runs:
        payload = load_evaluation_run(path)
        if not payload or "retrieval_metrics" not in payload:
            continue
        if fallback_data is None:
            fallback_path, fallback_data = path, payload
        if payload.get("faithfulness_metrics") is not None:
            return path, payload
    return fallback_path, fallback_data


def load_topk_comparison(
    results_dir: Path = EVALUATION_RESULTS_DIR,
) -> dict[str, Any] | None:
    """Load the newest Top-K comparison JSON if present."""
    if not results_dir.exists():
        return None
    files = sorted(
        results_dir.glob("topk_comparison_*.json"),
        key=lambda p: p.name,
        reverse=True,
    )
    for path in files:
        data = _read_json_safe(path)
        if isinstance(data, dict) and data.get("comparisons"):
            return data
    return None


def load_overview_stats(
    metadata_path: Path = METADATA_CSV_PATH,
    extraction_summary_path: Path = EXTRACTION_SUMMARY_PATH,
    chunks_path: Path = CHUNKS_PATH,
    index_manifest_path: Path = INDEX_MANIFEST_PATH,
    faiss_index_path: Path = FAISS_INDEX_PATH,
    questions_path: Path = TEST_QUESTIONS_PATH,
    results_dir: Path = EVALUATION_RESULTS_DIR,
) -> dict[str, Any]:
    """Load real project-wide metrics for the Project Overview page."""
    pdf_count = 0
    txt_count = 0
    total_docs = 0

    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        total_docs = len(rows)
        pdf_count = sum(1 for r in rows if (r.get("format") or "").strip().lower() == "pdf")
        txt_count = sum(1 for r in rows if (r.get("format") or "").strip().lower() == "txt")

    chunks_data = _read_json_safe(chunks_path)
    total_chunks = len(chunks_data) if isinstance(chunks_data, list) else 0

    manifest = _read_json_safe(index_manifest_path)
    vector_store_ready = (
        faiss_index_path.exists()
        and faiss_index_path.stat().st_size > 0
        and isinstance(manifest, dict)
    )
    total_vectors = int(manifest.get("total_chunks", 0)) if vector_store_ready else 0
    embedding_model = (
        str(manifest.get("embedding_model", EMBEDDING_MODEL_NAME))
        if isinstance(manifest, dict)
        else EMBEDDING_MODEL_NAME
    )

    questions_data = _read_json_safe(questions_path)
    total_questions = len(questions_data) if isinstance(questions_data, list) else 0

    extraction_summary = _read_json_safe(extraction_summary_path)
    total_words = (
        int(extraction_summary.get("total_words", 0))
        if isinstance(extraction_summary, dict)
        else 0
    )

    latest_path, latest_eval = load_latest_evaluation_run(results_dir)
    retrieval_hit_rate: float | None = None
    avg_faithfulness: float | None = None
    eval_top_k: int | None = None

    if isinstance(latest_eval, dict):
        rm = latest_eval.get("retrieval_metrics") or {}
        if "hit_rate" in rm:
            retrieval_hit_rate = float(rm["hit_rate"])
            eval_top_k = rm.get("top_k")
        fm = latest_eval.get("faithfulness_metrics")
        if isinstance(fm, dict) and fm.get("average_faithfulness_score") is not None:
            avg_faithfulness = float(fm["average_faithfulness_score"])

    return {
        "total_documents": total_docs,
        "pdf_documents": pdf_count,
        "txt_documents": txt_count,
        "total_words": total_words,
        "total_chunks": total_chunks,
        "total_vectors": total_vectors,
        "vector_store_ready": vector_store_ready,
        "embedding_model": embedding_model,
        "total_evaluation_questions": total_questions,
        "retrieval_hit_rate": retrieval_hit_rate,
        "evaluation_top_k": eval_top_k,
        "average_faithfulness_score": avg_faithfulness,
        "latest_evaluation_file": latest_path.name if latest_path else None,
    }


def load_dataset_explorer_rows(
    metadata_path: Path = METADATA_CSV_PATH,
    extraction_summary_path: Path = EXTRACTION_SUMMARY_PATH,
    chunks_path: Path = CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """Merge metadata.csv with processed extraction stats and chunk counts."""
    if not metadata_path.exists():
        return []

    summary = _read_json_safe(extraction_summary_path)
    stats_by_doc_id: dict[str, dict[str, Any]] = {}
    if isinstance(summary, dict):
        for stat in summary.get("per_document_stats", []):
            stats_by_doc_id[str(stat.get("doc_id", ""))] = stat

    chunks = _read_json_safe(chunks_path)
    chunk_counts: Counter[str] = Counter()
    if isinstance(chunks, list):
        for chunk in chunks:
            doc_id = str(chunk.get("document_id", ""))
            if doc_id:
                chunk_counts[doc_id] += 1

    rows: list[dict[str, Any]] = []
    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        for record in csv.DictReader(f):
            doc_id = str(record.get("doc_id", "")).strip()
            stat = stats_by_doc_id.get(doc_id)
            num_chunks = chunk_counts.get(doc_id, 0)
            if stat is not None and int(stat.get("word_count", 0)) > 0:
                status = "Processed"
            elif summary is None:
                status = "Not processed yet"
            else:
                status = "Empty / Missing"

            rows.append(
                {
                    "doc_id": doc_id,
                    "filename": str(record.get("filename", "")).strip(),
                    "format": str(record.get("format", "")).strip().upper(),
                    "title": str(record.get("title", "")).strip(),
                    "topic": str(record.get("topic", "")).strip(),
                    "source_name": str(record.get("source_name", "")).strip(),
                    "source_url": str(record.get("source_url", "")).strip(),
                    "license": str(record.get("license", "")).strip(),
                    "date_collected": str(record.get("date_collected", "")).strip(),
                    "processing_status": status,
                    "word_count": int(stat.get("word_count", 0)) if stat else 0,
                    "chunk_count": num_chunks,
                }
            )
    return rows


def filter_dataset_rows(
    rows: list[dict[str, Any]],
    search_query: str = "",
    topic_filter: str = "All",
    format_filter: str = "All",
) -> list[dict[str, Any]]:
    """Filter dataset explorer rows by search text, topic substring, and format."""
    q = search_query.strip().lower()
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if format_filter != "All" and row.get("format") != format_filter:
            continue
        if topic_filter != "All":
            row_topics = [t.strip() for t in row.get("topic", "").split(";") if t.strip()]
            if topic_filter not in row_topics:
                continue
        if q:
            haystack = " ".join(
                [
                    row.get("filename", ""),
                    row.get("title", ""),
                    row.get("topic", ""),
                    row.get("source_name", ""),
                ]
            ).lower()
            if q not in haystack:
                continue
        filtered.append(row)
    return filtered


def classify_evaluation_status(row: dict[str, Any]) -> str:
    """Return human-readable status badge text for an evaluation row."""
    if row.get("error"):
        return "Error"
    if row.get("answerable") is False:
        return "Unanswerable"
    if row.get("hit_at_k") == 1:
        return "Hit"
    if row.get("hit_at_k") == 0:
        return "Miss"
    return "Evaluated"


def filter_evaluation_rows(
    rows: list[dict[str, Any]],
    topic_filter: str = "All",
    difficulty_filter: str = "All",
    status_filter: str = "All",
) -> list[dict[str, Any]]:
    """Filter evaluation result records by topic, difficulty, and status."""
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if topic_filter != "All" and row.get("topic") != topic_filter:
            continue
        if difficulty_filter != "All" and row.get("difficulty") != difficulty_filter:
            continue
        status = classify_evaluation_status(row)
        if status_filter != "All" and status != status_filter:
            continue
        filtered.append(row)
    return filtered


def load_example_questions(
    questions_path: Path = TEST_QUESTIONS_PATH,
    limit: int = 6,
) -> list[str]:
    """Load sample questions across topics from the Phase 7 dataset."""
    data = _read_json_safe(questions_path)
    if not isinstance(data, list) or not data:
        return [
            "What is supervised learning?",
            "Explain overfitting and underfitting in machine learning.",
            "How does K-fold cross validation work?",
        ]

    seen_topics: set[str] = set()
    examples: list[str] = []
    for item in data:
        if not item.get("answerable", True):
            continue
        topic = str(item.get("topic", ""))
        if topic not in seen_topics:
            seen_topics.add(topic)
            examples.append(str(item["question"]))
        if len(examples) >= limit:
            break
    return examples
