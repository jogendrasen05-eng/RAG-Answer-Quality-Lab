"""Phase 8: Generate evaluation_report.md from real JSON evaluation results."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from src.config import EVALUATION_REPORT_PATH, EVALUATION_RESULTS_DIR


def _ascii_bar(value: float, width: int = 20) -> str:
    """Render a compact Unicode bar for [0, 1] metrics."""
    clamped = max(0.0, min(1.0, value))
    filled = round(clamped * width)
    return "█" * filled + "░" * (width - filled)


def _select_failure_cases(
    results: list[dict[str, Any]],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return worst retrieval cases (missed in Top-K first, then lowest RR)."""
    answerable = [r for r in results if r.get("answerable") is True]
    ranked = sorted(
        answerable,
        key=lambda r: (
            int(r.get("hit_at_k") or 0),
            float(r.get("reciprocal_rank") or 0.0),
            float(r.get("top_similarity_score") or 0.0),
        ),
    )
    misses_or_low = [
        r
        for r in ranked
        if (r.get("hit_at_k") == 0) or (float(r.get("reciprocal_rank") or 0.0) < 1.0)
    ]
    return misses_or_low[:limit]


def build_evaluation_report_markdown(
    main_payload: dict[str, Any],
    topk_payload: dict[str, Any] | None = None,
    main_json_rel: str | None = None,
) -> str:
    """Render Markdown evaluation report strictly from observed run outputs."""
    cfg = main_payload["run_config"]
    rm = main_payload["retrieval_metrics"]
    fm = main_payload.get("faithfulness_metrics")
    results = main_payload.get("results", [])

    lines: list[str] = [
        "# Phase 8 Evaluation Report — RAG Answer Quality Lab",
        "",
        f"**Run ID:** `{cfg.get('run_id')}`  ",
        f"**Timestamp (UTC):** `{cfg.get('timestamp_utc')}`  ",
        f"**Evaluation Mode:** `{cfg.get('mode')}`  ",
    ]
    if main_json_rel:
        lines.append(f"**Source Artifact:** [{main_json_rel}]({main_json_rel})  ")
    lines.extend(
        [
            "",
            "## 1. Evaluation Methodology",
            "",
            "- **Document-Level Retrieval Evaluation:** A query counts as a hit at rank `K` (`Hit@K = 1`) when at least one filename in `expected_source_documents` appears among the top `K` retrieved chunks (`source_filename`). Duplicate chunks from the same document do not inflate Hit-Rate or MRR.",
            "- **Exclusion of Unanswerable Queries:** Out-of-scope (`answerable: false`) questions have empty expected sources and are excluded from `Hit@1`, `Hit@3`, `Hit@5`, and `MRR`, then analyzed separately.",
            "- **Claim-Level Faithfulness Rubric:** Answers are decomposed into atomic factual claims verified strictly against the retrieved `<context_data>` (`supported`, `unsupported`, `uncertain`). `Faithfulness = supported / (supported + unsupported + uncertain)`. Answers with 0 factual claims (empty outputs or refusals) are marked Not Applicable rather than `1.0`.",
            "",
            "## 2. Dataset Size & Model Configuration",
            "",
            f"- **Total Questions:** {rm['total_questions']}",
            f"- **Answerable Questions Evaluated:** {rm['answerable_evaluated']}",
            f"- **Unanswerable Questions Separated:** {rm['unanswerable_separated']}",
            f"- **Embedding Model:** `{cfg.get('embedding_model')}`",
            f"- **Configured Top-K:** `{cfg.get('top_k')}`",
            f"- **Similarity Threshold:** `{cfg.get('similarity_threshold')}`",
            f"- **Generator Model:** `{cfg.get('generator_model') or 'Not run (retrieval-only mode / missing GEMINI_API_KEY)'}`",
            f"- **Evaluator Model:** `{cfg.get('evaluator_model') or 'Not run (retrieval-only mode / missing GEMINI_API_KEY)'}`",
            "",
            "## 3. Retrieval Metrics Summary",
            "",
            "| Metric | Value |",
            "| :--- | :---: |",
            f"| Successful Queries (Top-{rm['top_k']}) | {rm['successful_queries']} / {rm['answerable_evaluated']} |",
            f"| Hit@1 | {rm['hit_at_1']:.4f} |",
            f"| Hit@3 | {rm['hit_at_3']:.4f} |",
            f"| Hit@5 | {rm['hit_at_5']:.4f} |",
            f"| Mean Reciprocal Rank (MRR) | {rm['mrr']:.4f} |",
            f"| Avg Retrieval Latency (ms) | {rm['avg_retrieval_latency_ms']:.2f} |",
            f"| Min / Max Latency (ms) | {rm['min_retrieval_latency_ms']:.2f} / {rm['max_retrieval_latency_ms']:.2f} |",
            "",
            "### Chart: Hit@1, Hit@3, and Hit@5",
            "",
            "```mermaid",
            "xychart-beta",
            '    title "Retrieval Hit-Rate by Cutoff (Answerable Queries)"',
            '    x-axis ["Hit@1", "Hit@3", "Hit@5", "MRR"]',
            '    y-axis "Score" 0 --> 1',
            f"    bar [{rm['hit_at_1']:.4f}, {rm['hit_at_3']:.4f}, {rm['hit_at_5']:.4f}, {rm['mrr']:.4f}]",
            "```",
            "",
            "```text",
            f"Hit@1 | {_ascii_bar(rm['hit_at_1'])} | {rm['hit_at_1']:.4f}",
            f"Hit@3 | {_ascii_bar(rm['hit_at_3'])} | {rm['hit_at_3']:.4f}",
            f"Hit@5 | {_ascii_bar(rm['hit_at_5'])} | {rm['hit_at_5']:.4f}",
            f"MRR   | {_ascii_bar(rm['mrr'])} | {rm['mrr']:.4f}",
            "```",
            "",
        ]
    )

    # Difficulty breakdown
    diff_bd = rm.get("difficulty_breakdown", {})
    if diff_bd:
        lines.extend(
            [
                "### Difficulty Breakdown",
                "",
                "| Difficulty | Count | Hit@1 | Hit@3 | Hit@5 | MRR |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for diff in ("easy", "medium", "hard"):
            if diff in diff_bd:
                d = diff_bd[diff]
                lines.append(
                    f"| {diff} | {d['count']} | {d['hit_at_1']:.4f} | {d['hit_at_3']:.4f} | {d['hit_at_5']:.4f} | {d['mrr']:.4f} |"
                )
        lines.append("")

    # Topic-wise chart + table
    topic_bd = rm.get("topic_breakdown", {})
    if topic_bd:
        sorted_topics = sorted(
            topic_bd.items(), key=lambda kv: (kv[1]["hit_at_5"], kv[1]["mrr"])
        )
        topic_labels = ", ".join(f'"{t}"' for t, _ in sorted_topics)
        topic_vals = ", ".join(f"{v['hit_at_5']:.4f}" for _, v in sorted_topics)
        lines.extend(
            [
                "### Chart: Topic-Wise Retrieval Performance (Hit@5 & MRR)",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "Topic-Wise Hit@5 Performance"',
                f"    x-axis [{topic_labels}]",
                '    y-axis "Hit@5" 0 --> 1',
                f"    bar [{topic_vals}]",
                "```",
                "",
                "| Topic | Queries | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms) | Visual (Hit@5) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for topic, stats in sorted_topics:
            lines.append(
                f"| {topic} | {stats['count']} | {stats['hit_at_1']:.4f} | {stats['hit_at_3']:.4f} | "
                f"{stats['hit_at_5']:.4f} | {stats['mrr']:.4f} | {stats['avg_latency_ms']:.2f} | "
                f"`{_ascii_bar(stats['hit_at_5'], 12)}` |"
            )
        lines.append("")

    # Retrieval latency chart (per-query buckets or comparison)
    all_latencies = [
        float(r["retrieval_latency_ms"])
        for r in results
        if r.get("retrieval_latency_ms") is not None
    ]
    if all_latencies:
        lines.extend(
            [
                "### Chart: Retrieval Latency Summary",
                "",
                f"- **Min Latency:** {min(all_latencies):.2f} ms",
                f"- **Median Latency:** {sorted(all_latencies)[len(all_latencies) // 2]:.2f} ms",
                f"- **Average Latency:** {sum(all_latencies) / len(all_latencies):.2f} ms",
                f"- **Max Latency:** {max(all_latencies):.2f} ms",
                "",
            ]
        )

    # Top-K comparison
    if topk_payload and topk_payload.get("comparisons"):
        comps = topk_payload["comparisons"]
        k_labels = ", ".join(f'"Top-{c["top_k"]}"' for c in comps)
        hit_vals = ", ".join(f"{c['hit_rate']:.4f}" for c in comps)
        lat_vals = ", ".join(f"{c['avg_retrieval_latency_ms']:.2f}" for c in comps)
        max_lat = max(c["avg_retrieval_latency_ms"] for c in comps) * 1.25 or 10.0

        lines.extend(
            [
                "## 4. Top-K Comparison Experiment (K = 1, 3, 5)",
                "",
                "| Top-K | Hit-Rate | MRR | Avg Retrieval Latency (ms) | Avg Faithfulness |",
                "| :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for c in comps:
            lines.append(
                f"| {c['top_k']} | {c['hit_rate']:.4f} | {c['mrr']:.4f} | "
                f"{c['avg_retrieval_latency_ms']:.2f} | Not evaluated (retrieval-only) |"
            )
        lines.extend(
            [
                "",
                "```mermaid",
                "xychart-beta",
                '    title "Retrieval Latency Across Top-K Settings (ms)"',
                f"    x-axis [{k_labels}]",
                f'    y-axis "Avg Latency (ms)" 0 --> {max_lat:.2f}',
                f"    bar [{lat_vals}]",
                "```",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "Retrieval Hit-Rate Across Top-K Settings"',
                f"    x-axis [{k_labels}]",
                '    y-axis "Hit-Rate" 0 --> 1',
                f"    bar [{hit_vals}]",
                "```",
                "",
                "> Note: Higher Top-K increases candidate recall (`Hit-Rate`) at the cost of injecting more distracting chunks into the LLM prompt; higher Top-K does not automatically yield better or more faithful answers.",
                "",
            ]
        )

    # Faithfulness metrics section
    lines.extend(["## 5. Answer Faithfulness & Unanswerable Evaluation", ""])
    if fm is None:
        unans = rm["unanswerable_summary"]
        lines.extend(
            [
                "> **Status:** Pending live LLM execution (`GEMINI_API_KEY` is not configured locally, so `full` mode generation and LLM-based faithfulness auditing were not run).",
                "",
                "### Faithfulness Score Distribution",
                "",
                "Not generated yet because `full` mode requires a valid `GEMINI_API_KEY` in `.env`.",
                "",
                "### Unanswerable Queries (Retrieval Behavior Observed)",
                "",
                f"- **Unanswerable Questions Tested:** {unans['count']}",
                f"- **Average Top Similarity Score:** {unans['avg_top_similarity_score']}",
                f"- **Max Top Similarity Score:** {unans['max_top_similarity_score']}",
                f"- **Average Retrieval Latency:** {unans['avg_retrieval_latency_ms']:.2f} ms",
                "- **Refusal Accuracy / Unsupported Answer Rate:** Pending live `full` mode run with `GEMINI_API_KEY` (verified with mocked LLMs in unit tests).",
                "",
            ]
        )
    else:
        unans = fm["unanswerable_metrics"]
        applicable_scores = [
            float(r["faithfulness_score"])
            for r in results
            if r.get("answerable") is True and r.get("faithfulness_score") is not None
        ]
        b0 = sum(1 for s in applicable_scores if s < 0.5)
        b1 = sum(1 for s in applicable_scores if 0.5 <= s < 0.8)
        b2 = sum(1 for s in applicable_scores if 0.8 <= s < 1.0)
        b3 = sum(1 for s in applicable_scores if s == 1.0)
        lines.extend(
            [
                "| Metric | Value |",
                "| :--- | :---: |",
                f"| Applicable Answers Scored | {fm['applicable_faithfulness_count']} (Not Applicable: {fm['not_applicable_count']}) |",
                f"| Average Faithfulness Score | {fm['average_faithfulness_score']} |",
                f"| Supported / Unsupported / Uncertain Claims | {fm['total_supported_claims']} / {fm['total_unsupported_claims']} / {fm['total_uncertain_claims']} |",
                f"| Avg Generation Latency (s) | {fm['avg_generation_latency_s']} |",
                f"| Avg Evaluation Latency (s) | {fm['avg_evaluation_latency_s']} |",
                f"| Unanswerable Refusal Accuracy | {unans['refusal_accuracy']} ({unans['refused_correctly_count']}/{unans['total_unanswerable']}) |",
                f"| Unanswerable Unsupported Answer Rate | {unans['unsupported_answer_rate']} |",
                f"| Unanswerable Invented Source Rate | {unans['invented_sources_rate']} |",
                "",
                "### Chart: Faithfulness Score Distribution",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "Faithfulness Score Bucket Distribution"',
                '    x-axis ["<0.50", "0.50-0.79", "0.80-0.99", "1.00"]',
                '    y-axis "Answers" 0 --> ' + str(max(1, len(applicable_scores))),
                f"    bar [{b0}, {b1}, {b2}, {b3}]",
                "```",
                "",
            ]
        )

    # Failure cases
    failures = _select_failure_cases(results, limit=5)
    lines.extend(["## 6. Top Failure / Low-Rank Cases", ""])
    if not failures:
        lines.append("No retrieval misses or sub-rank-1 results observed in this run.")
    else:
        lines.extend(
            [
                "| Question ID | Topic | Hit@5 | RR | Expected Source(s) | Top Retrieved Source(s) | Top Sim |",
                "| :--- | :--- | :---: | :---: | :--- | :--- | :---: |",
            ]
        )
        for f in failures:
            exp_str = ", ".join(f.get("expected_source_documents", []))
            ret_str = ", ".join(f.get("unique_retrieved_documents", [])[:3])
            lines.append(
                f"| `{f['question_id']}` | {f['topic']} | {f['hit_at_5']} | "
                f"{f['reciprocal_rank']:.3f} | `{exp_str}` | `{ret_str}` | {f['top_similarity_score']} |"
            )
    lines.extend(
        [
            "",
            "## 7. Actual Execution Statistics",
            "",
            f"- **Errors Encountered:** {main_payload.get('error_count', 0)}",
            f"- **Total Records Exported:** {len(results)}",
            "",
            "## 8. Limitations & Recommendations",
            "",
            "1. **Dense Embedding Surface Mismatch on Mathematical Notation:** CS229 PDFs contain equations and notation where compact MiniLM embeddings may rank high-level conceptual text higher than exact formula passages; hybrid BM25 + dense retrieval or formula-aware chunking is recommended.",
            "2. **Similarity Score Calibration:** Cosine similarity scores on normalized vectors are uncalibrated geometric distances; even out-of-scope queries return non-zero cosine similarities "
            f"(observed unanswerable avg top score: `{rm['unanswerable_summary'].get('avg_top_similarity_score')}`, "
            f"max: `{rm['unanswerable_summary'].get('max_top_similarity_score')}`), requiring threshold tuning or model refusal gating.",
            "3. **LLM Evaluation Dependency:** Live end-to-end generation and faithfulness scoring depend on external Gemini API access and quota.",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> int:
    """Generate evaluation_report.md from saved result JSON files."""
    parser = argparse.ArgumentParser(
        description="Build evaluation/evaluation_report.md from run artifacts."
    )
    parser.add_argument("--main-json", type=Path, required=True, help="Main evaluation JSON path.")
    parser.add_argument("--topk-json", type=Path, default=None, help="Optional Top-K comparison JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        default=EVALUATION_REPORT_PATH,
        help="Output Markdown report path.",
    )
    args = parser.parse_args()

    if not args.main_json.exists():
        print(f"Error: {args.main_json} not found.", file=sys.stderr)
        return 1

    main_payload = json.loads(args.main_json.read_text(encoding="utf-8"))
    topk_payload = (
        json.loads(args.topk_json.read_text(encoding="utf-8"))
        if args.topk_json and args.topk_json.exists()
        else None
    )
    try:
        rel_str = str(args.main_json.resolve().relative_to(EVALUATION_REPORT_PATH.parent.resolve())).replace("\\", "/")
    except ValueError:
        rel_str = str(args.main_json).replace("\\", "/")

    md = build_evaluation_report_markdown(
        main_payload=main_payload,
        topk_payload=topk_payload,
        main_json_rel=rel_str,
    )
    args.output.write_text(md, encoding="utf-8")
    print(f"Generated report: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
