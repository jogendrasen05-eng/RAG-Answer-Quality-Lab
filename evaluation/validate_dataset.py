"""Phase 7: Validation and statistical reporting for the evaluation dataset."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

from src.config import (
    DATASET_EVAL_REPORT_PATH,
    METADATA_CSV_PATH,
    TEST_QUESTIONS_PATH,
)

REQUIRED_FIELDS = (
    "question_id",
    "question",
    "topic",
    "difficulty",
    "expected_source_documents",
    "reference_answer",
    "answerable",
)
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
MIN_ANSWERABLE_QUESTIONS = 50


def load_valid_source_filenames(metadata_path: Path = METADATA_CSV_PATH) -> set[str]:
    """Load the set of valid document filenames from data/metadata.csv."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {row["filename"].strip() for row in reader if row.get("filename")}


def validate_evaluation_dataset(
    questions_path: Path = TEST_QUESTIONS_PATH,
    metadata_path: Path = METADATA_CSV_PATH,
    min_answerable: int = MIN_ANSWERABLE_QUESTIONS,
) -> dict[str, Any]:
    """Validate evaluation questions JSON and compute dataset statistics.

    Returns:
        Dictionary with ``is_valid``, ``errors``, and ``statistics``.
    """
    errors: list[str] = []

    if not questions_path.exists():
        return {
            "is_valid": False,
            "errors": [f"Evaluation dataset file not found: {questions_path}"],
            "statistics": {},
        }

    try:
        data = json.loads(questions_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "is_valid": False,
            "errors": [f"Invalid JSON in {questions_path}: {exc}"],
            "statistics": {},
        }

    if not isinstance(data, list):
        return {
            "is_valid": False,
            "errors": ["Root JSON structure must be a list of question objects."],
            "statistics": {},
        }

    valid_sources = load_valid_source_filenames(metadata_path)
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    answerable_count = 0
    unanswerable_count = 0
    difficulty_all: Counter[str] = Counter()
    difficulty_answerable: Counter[str] = Counter()
    topic_counts: Counter[str] = Counter()
    source_doc_counts: Counter[str] = Counter()

    for idx, record in enumerate(data):
        prefix = f"Record[{idx}]"
        if not isinstance(record, dict):
            errors.append(f"{prefix}: record must be a JSON object.")
            continue

        missing_fields = [field for field in REQUIRED_FIELDS if field not in record]
        if missing_fields:
            errors.append(f"{prefix}: missing required fields {missing_fields}.")
            continue

        qid = record["question_id"]
        question = record["question"]
        topic = record["topic"]
        difficulty = record["difficulty"]
        expected_sources = record["expected_source_documents"]
        reference_answer = record["reference_answer"]
        answerable = record["answerable"]

        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"{prefix}: question_id must be a non-empty string.")
        else:
            clean_id = qid.strip()
            if clean_id in seen_ids:
                errors.append(f"{prefix}: duplicate question_id '{clean_id}'.")
            seen_ids.add(clean_id)
            prefix = f"{clean_id}"

        if not isinstance(question, str) or not question.strip():
            errors.append(f"{prefix}: question must be a non-empty string.")
        else:
            norm_q = " ".join(question.lower().split())
            if norm_q in seen_questions:
                errors.append(f"{prefix}: duplicate question '{question}'.")
            seen_questions.add(norm_q)

        if not isinstance(topic, str) or not topic.strip():
            errors.append(f"{prefix}: topic must be a non-empty string.")
        else:
            topic_counts[topic.strip()] += 1

        if not isinstance(difficulty, str) or difficulty not in VALID_DIFFICULTIES:
            errors.append(
                f"{prefix}: invalid difficulty '{difficulty}'. Must be one of {sorted(VALID_DIFFICULTIES)}."
            )
        else:
            difficulty_all[difficulty] += 1

        if not isinstance(answerable, bool):
            errors.append(f"{prefix}: 'answerable' must be a boolean.")
            continue

        if not isinstance(expected_sources, list) or not all(
            isinstance(s, str) for s in expected_sources
        ):
            errors.append(f"{prefix}: expected_source_documents must be a list of strings.")
            continue

        if not isinstance(reference_answer, str) or not reference_answer.strip():
            errors.append(f"{prefix}: reference_answer must be a non-empty string.")

        if answerable:
            answerable_count += 1
            if difficulty in VALID_DIFFICULTIES:
                difficulty_answerable[difficulty] += 1
            if not expected_sources:
                errors.append(
                    f"{prefix}: answerable question must specify at least one expected_source_document."
                )
            for src in expected_sources:
                if src not in valid_sources:
                    errors.append(
                        f"{prefix}: expected source '{src}' does not exist in {metadata_path.name}."
                    )
                else:
                    source_doc_counts[src] += 1
        else:
            unanswerable_count += 1
            if expected_sources:
                errors.append(
                    f"{prefix}: unanswerable question must have an empty expected_source_documents list."
                )

    if answerable_count < min_answerable:
        errors.append(
            f"Minimum answerable question count not met: found {answerable_count}, "
            f"required at least {min_answerable}."
        )

    uncovered_docs = sorted(valid_sources - set(source_doc_counts.keys()))

    statistics: dict[str, Any] = {
        "total_questions": len(data),
        "answerable_questions": answerable_count,
        "unanswerable_questions": unanswerable_count,
        "difficulty_distribution_all": {
            d: difficulty_all.get(d, 0) for d in ("easy", "medium", "hard")
        },
        "difficulty_distribution_answerable": {
            d: difficulty_answerable.get(d, 0) for d in ("easy", "medium", "hard")
        },
        "topic_distribution": dict(sorted(topic_counts.items())),
        "total_corpus_documents": len(valid_sources),
        "covered_documents_count": len(source_doc_counts),
        "source_document_coverage": dict(sorted(source_doc_counts.items())),
        "uncovered_documents": uncovered_docs,
    }

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "statistics": statistics,
    }


def write_dataset_report(
    validation_result: dict[str, Any],
    report_path: Path = DATASET_EVAL_REPORT_PATH,
) -> None:
    """Write a markdown statistics and validation report to evaluation/dataset_report.md."""
    stats = validation_result["statistics"]
    diff_ans = stats["difficulty_distribution_answerable"]
    diff_all = stats["difficulty_distribution_all"]

    lines = [
        "# Phase 7 Evaluation Dataset Report",
        "",
        f"**Validation Status:** {'PASSED' if validation_result['is_valid'] else 'FAILED'}  ",
        "**Dataset File:** [evaluation/test_questions.json](test_questions.json)",
        "",
        "## 1. Summary Statistics",
        "",
        f"- **Total questions:** {stats['total_questions']}",
        f"- **Answerable questions:** {stats['answerable_questions']}",
        f"- **Unanswerable questions:** {stats['unanswerable_questions']}",
        (
            f"- **Answerable difficulty split:** "
            f"easy = {diff_ans['easy']}, medium = {diff_ans['medium']}, hard = {diff_ans['hard']}"
        ),
        (
            f"- **All questions difficulty split:** "
            f"easy = {diff_all['easy']}, medium = {diff_all['medium']}, hard = {diff_all['hard']}"
        ),
        (
            f"- **Corpus source coverage:** "
            f"{stats['covered_documents_count']} / {stats['total_corpus_documents']} documents covered"
        ),
        f"- **Documents not covered:** {len(stats['uncovered_documents'])}",
        "",
        "## 2. Topic Distribution",
        "",
        "| Topic | Question Count |",
        "| :--- | :---: |",
    ]

    for topic, count in stats["topic_distribution"].items():
        lines.append(f"| {topic} | {count} |")

    lines.extend(
        [
            "",
            "## 3. Source Document Coverage",
            "",
            "| Source Filename | Questions Referencing Document |",
            "| :--- | :---: |",
        ]
    )

    for doc, count in stats["source_document_coverage"].items():
        lines.append(f"| `{doc}` | {count} |")

    if stats["uncovered_documents"]:
        lines.extend(["", "## 4. Documents Not Covered by Questions", ""])
        for doc in stats["uncovered_documents"]:
            lines.append(f"- `{doc}`")
    else:
        lines.extend(
            [
                "",
                "## 4. Documents Not Covered by Questions",
                "",
                "None — all 24 corpus documents are covered by at least one answerable question.",
            ]
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """Validate evaluation/test_questions.json and write evaluation/dataset_report.md."""
    parser = argparse.ArgumentParser(
        description="Validate the Phase 7 evaluation question dataset and generate statistics."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=TEST_QUESTIONS_PATH,
        help="Path to test_questions.json",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DATASET_EVAL_REPORT_PATH,
        help="Output path for dataset_report.md",
    )
    args = parser.parse_args()

    result = validate_evaluation_dataset(questions_path=args.questions)
    stats = result["statistics"]

    if not result["is_valid"]:
        print("=== Evaluation Dataset Validation FAILED ===")
        for err in result["errors"]:
            print(f"  - {err}")
        return 1

    write_dataset_report(result, report_path=args.report)

    print("=== Phase 7: Evaluation Dataset Validation PASSED ===")
    print(f"Total questions       : {stats['total_questions']}")
    print(f"Answerable questions  : {stats['answerable_questions']}")
    print(f"Unanswerable questions: {stats['unanswerable_questions']}")
    print(
        "Answerable difficulty : "
        f"easy={stats['difficulty_distribution_answerable']['easy']}, "
        f"medium={stats['difficulty_distribution_answerable']['medium']}, "
        f"hard={stats['difficulty_distribution_answerable']['hard']}"
    )
    print(
        f"Source coverage       : {stats['covered_documents_count']} / "
        f"{stats['total_corpus_documents']} documents"
    )
    print(f"Uncovered documents   : {len(stats['uncovered_documents'])}")
    print(f"Saved report          : {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
