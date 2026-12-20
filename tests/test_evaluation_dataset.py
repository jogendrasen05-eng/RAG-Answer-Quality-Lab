"""Unit and validation tests for Phase 7 evaluation dataset."""

import json
from pathlib import Path

from evaluation.validate_dataset import validate_evaluation_dataset
from src.config import METADATA_CSV_PATH, TEST_QUESTIONS_PATH


def test_real_evaluation_dataset_is_valid_and_meets_distribution() -> None:
    result = validate_evaluation_dataset(
        questions_path=TEST_QUESTIONS_PATH,
        metadata_path=METADATA_CSV_PATH,
    )
    assert result["is_valid"] is True, f"Validation errors: {result['errors']}"

    stats = result["statistics"]
    assert stats["answerable_questions"] >= 50
    assert stats["unanswerable_questions"] == 5
    assert stats["total_questions"] == 55
    assert stats["difficulty_distribution_answerable"] == {
        "easy": 20,
        "medium": 20,
        "hard": 10,
    }
    assert stats["covered_documents_count"] == stats["total_corpus_documents"] == 24
    assert stats["uncovered_documents"] == []


def test_validate_evaluation_dataset_catches_bad_records(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_questions.json"
    bad_records = [
        {
            "question_id": "Q001",
            "question": "What is ML?",
            "topic": "ML",
            "difficulty": "impossible",
            "expected_source_documents": ["nonexistent_file.pdf"],
            "reference_answer": "",
            "answerable": True,
        },
        {
            "question_id": "Q001",
            "question": "What is ML?",
            "topic": "ML",
            "difficulty": "easy",
            "expected_source_documents": ["google_intro_what_is_ml.txt"],
            "reference_answer": "Something",
            "answerable": False,
        },
    ]
    bad_file.write_text(json.dumps(bad_records), encoding="utf-8")

    result = validate_evaluation_dataset(
        questions_path=bad_file,
        metadata_path=METADATA_CSV_PATH,
        min_answerable=50,
    )
    assert result["is_valid"] is False
    error_text = "\n".join(result["errors"])
    assert "duplicate question_id" in error_text
    assert "duplicate question" in error_text
    assert "invalid difficulty" in error_text
    assert "does not exist" in error_text
    assert "reference_answer must be a non-empty string" in error_text
    assert "unanswerable question must have an empty" in error_text
