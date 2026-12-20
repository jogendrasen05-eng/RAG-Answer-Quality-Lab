"""Phase 8: Configurable, resumable evaluation runner for retrieval and full RAG."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from evaluation.evaluate_faithfulness import (
    FAITHFULNESS_RUBRIC,
    FaithfulnessEvaluator,
    evaluate_unanswerable_response,
    summarize_faithfulness_results,
)
from evaluation.evaluate_retrieval import (
    compare_top_k_retrieval,
    evaluate_single_retrieval,
    load_test_questions,
    summarize_retrieval_results,
)
from src.config import (
    DEFAULT_EVAL_TOP_K,
    DEFAULT_SIMILARITY_THRESHOLD,
    EVALUATION_RESULTS_DIR,
    TEST_QUESTIONS_PATH,
)
from src.llm_client import GeminiClient, LLMConfigurationError, LLMGenerationError
from src.rag_pipeline import RAGPipeline, construct_context_and_sources
from src.retriever import SemanticRetriever

CSV_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "mode",
    "top_k",
    "similarity_threshold",
    "embedding_model",
    "generator_model",
    "evaluator_model",
    "question_id",
    "question",
    "topic",
    "difficulty",
    "answerable",
    "expected_source_documents",
    "retrieved_source_documents",
    "similarity_scores",
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "hit_at_k",
    "reciprocal_rank",
    "generated_answer",
    "retrieved_context",
    "supported_claims",
    "unsupported_claims",
    "uncertain_claims",
    "total_factual_claims",
    "faithfulness_score",
    "refused_correctly",
    "generated_unsupported_claims",
    "invented_sources",
    "retrieval_latency_ms",
    "generation_latency_s",
    "evaluation_latency_s",
    "error",
]


def generate_run_id() -> tuple[str, str]:
    """Generate a unique run identifier and UTC ISO timestamp."""
    now = datetime.now(timezone.utc)
    ts_compact = now.strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:6]
    return f"run_{ts_compact}_{short_uid}", now.isoformat()


def _format_csv_cell(value: Any) -> Any:
    """Serialize list/dict values cleanly for flat CSV export."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_results_files(
    json_path: Path,
    csv_path: Path,
    payload: dict[str, Any],
) -> None:
    """Persist structured JSON and flat CSV evaluation results to disk."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    run_cfg = payload.get("run_config", {})
    rows = payload.get("results", [])

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            flat_row = {
                "run_id": run_cfg.get("run_id", ""),
                "timestamp_utc": run_cfg.get("timestamp_utc", ""),
                "mode": run_cfg.get("mode", ""),
                "top_k": run_cfg.get("top_k", ""),
                "similarity_threshold": run_cfg.get("similarity_threshold", ""),
                "embedding_model": run_cfg.get("embedding_model", ""),
                "generator_model": run_cfg.get("generator_model", ""),
                "evaluator_model": run_cfg.get("evaluator_model", ""),
            }
            for col in CSV_COLUMNS:
                if col not in flat_row:
                    flat_row[col] = _format_csv_cell(row.get(col))
            writer.writerow(flat_row)


def _evaluate_question_full(
    question_rec: dict[str, Any],
    rag_pipeline: RAGPipeline,
    faithfulness_evaluator: FaithfulnessEvaluator,
    top_k: int,
    similarity_threshold: float | None,
) -> dict[str, Any]:
    """Run retrieval, grounded generation, and claim-level faithfulness for one question."""
    retrieval_resp = rag_pipeline.retriever.retrieve(
        query=question_rec["question"],
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
    row = evaluate_single_retrieval(
        question_record=question_rec,
        retrieval_response=retrieval_resp,
        top_k=top_k,
    )

    retrieved_chunks = retrieval_resp.get("results", [])
    context_text, sources = construct_context_and_sources(retrieved_chunks)
    row["retrieved_context"] = context_text

    # Generate answer using RAGPipeline directly or reuse retrieved chunks carefully;
    # here we reuse rag_pipeline.answer_question? Calling rag_pipeline directly keeps
    # pipeline prompt & logic identical, or we invoke generator cleanly with single retrieval.
    # To avoid double retrieval latency overhead, run answer_question once and align metrics!
    rag_error: str | None = None
    gen_latency: float | None = None
    eval_latency: float | None = None
    generated_answer = ""

    try:
        # Build prompt via src.rag_pipeline helpers so retrieval happens only once per question
        from src.config import INSUFFICIENT_CONTEXT_MESSAGE
        from src.rag_pipeline import GROUNDED_SYSTEM_PROMPT, build_user_prompt

        if not retrieved_chunks:
            generated_answer = INSUFFICIENT_CONTEXT_MESSAGE
            gen_latency = 0.0
        else:
            user_prompt = build_user_prompt(question_rec["question"], context_text)
            llm_resp = rag_pipeline.llm_client.generate(
                system_prompt=GROUNDED_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            generated_answer = str(llm_resp.get("text", "")).strip()
            gen_latency = round(float(llm_resp.get("latency_seconds", 0.0)), 4)
    except (LLMConfigurationError, LLMGenerationError, ValueError, RuntimeError) as exc:
        rag_error = f"Generation error: {exc}"

    row["generated_answer"] = generated_answer
    row["generation_latency_s"] = gen_latency

    if rag_error is not None:
        row.update(
            {
                "supported_claims": None,
                "unsupported_claims": None,
                "uncertain_claims": None,
                "total_factual_claims": None,
                "faithfulness_score": None,
                "faithfulness_claims": [],
                "refused_correctly": None,
                "generated_unsupported_claims": None,
                "invented_sources": None,
                "evaluation_latency_s": None,
                "error": rag_error,
            }
        )
        return row

    faith_res = faithfulness_evaluator.evaluate(
        question=question_rec["question"],
        answer=generated_answer,
        retrieved_context=context_text,
    )
    eval_latency = faith_res.get("evaluation_latency_s")
    eval_error = faith_res.get("error")

    row.update(
        {
            "supported_claims": faith_res.get("supported_claims"),
            "unsupported_claims": faith_res.get("unsupported_claims"),
            "uncertain_claims": faith_res.get("uncertain_claims"),
            "total_factual_claims": faith_res.get("total_factual_claims"),
            "faithfulness_score": faith_res.get("faithfulness_score"),
            "faithfulness_claims": faith_res.get("claims", []),
            "evaluation_latency_s": eval_latency,
            "error": f"Faithfulness eval error: {eval_error}" if eval_error else None,
        }
    )

    if not row["answerable"]:
        unans_res = evaluate_unanswerable_response(
            answer=generated_answer,
            sources=sources,
            faithfulness_result=faith_res,
        )
        row["refused_correctly"] = unans_res["refused_correctly"]
        row["generated_unsupported_claims"] = unans_res["generated_unsupported_claims"]
        row["invented_sources"] = unans_res["invented_sources"]
    else:
        row["refused_correctly"] = None
        row["generated_unsupported_claims"] = None
        row["invented_sources"] = None

    return row


def run_evaluation(
    mode: str = "retrieval",
    top_k: int = DEFAULT_EVAL_TOP_K,
    limit: int | None = None,
    similarity_threshold: float | None = DEFAULT_SIMILARITY_THRESHOLD,
    questions_path: Path = TEST_QUESTIONS_PATH,
    results_dir: Path = EVALUATION_RESULTS_DIR,
    retriever: SemanticRetriever | None = None,
    rag_pipeline: RAGPipeline | None = None,
    faithfulness_evaluator: FaithfulnessEvaluator | None = None,
    model_name: str | None = None,
    eval_model_name: str | None = None,
    resume_path: Path | None = None,
    delay_seconds: float = 0.0,
) -> dict[str, Any]:
    """Execute retrieval-only or full RAG evaluation with checkpointing and resume."""
    if mode not in {"retrieval", "full"}:
        raise ValueError(f"mode must be 'retrieval' or 'full', got {mode!r}.")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k!r}.")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive or None, got {limit!r}.")

    questions = load_test_questions(questions_path)
    target_questions = questions[:limit] if limit is not None else questions

    active_retriever = (
        retriever
        if retriever is not None
        else (rag_pipeline.retriever if rag_pipeline is not None else SemanticRetriever())
    )

    active_pipeline = rag_pipeline
    active_evaluator = faithfulness_evaluator

    if mode == "full":
        if active_pipeline is None:
            gen_client = GeminiClient(model_name=model_name)
            active_pipeline = RAGPipeline(
                retriever=active_retriever,
                llm_client=gen_client,
                model_name=model_name,
            )
        if active_evaluator is None:
            eval_client = GeminiClient(model_name=eval_model_name or model_name)
            active_evaluator = FaithfulnessEvaluator(llm_client=eval_client)

    existing_by_qid: dict[str, dict[str, Any]] = {}
    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        prior = json.loads(resume_path.read_text(encoding="utf-8"))
        prior_cfg = prior.get("run_config", {})
        run_id = str(prior_cfg.get("run_id") or resume_path.stem)
        timestamp_utc = str(
            prior_cfg.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()
        )
        json_path = resume_path
        csv_path = resume_path.with_suffix(".csv")
        for item in prior.get("results", []):
            qid = item.get("question_id")
            if qid and item.get("error") is None:
                existing_by_qid[str(qid)] = item
    else:
        run_id, timestamp_utc = generate_run_id()
        json_path = results_dir / f"{run_id}.json"
        csv_path = results_dir / f"{run_id}.csv"

    run_config: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "mode": mode,
        "top_k": top_k,
        "limit": limit,
        "similarity_threshold": similarity_threshold,
        "questions_path": str(questions_path),
        "embedding_model": getattr(active_retriever, "model_name", "unknown"),
        "generator_model": (
            getattr(active_pipeline.llm_client, "model_name", None)
            if active_pipeline is not None
            else None
        ),
        "evaluator_model": (
            getattr(active_evaluator.llm_client, "model_name", None)
            if active_evaluator is not None
            else None
        ),
        "faithfulness_rubric": FAITHFULNESS_RUBRIC if mode == "full" else None,
        "resumed_completed_count": len(existing_by_qid),
    }

    results: list[dict[str, Any]] = []
    for idx, q_rec in enumerate(target_questions):
        qid = str(q_rec["question_id"])
        if qid in existing_by_qid:
            results.append(existing_by_qid[qid])
            continue

        if mode == "retrieval":
            retrieval_resp = active_retriever.retrieve(
                query=q_rec["question"],
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
            row = evaluate_single_retrieval(
                question_record=q_rec,
                retrieval_response=retrieval_resp,
                top_k=top_k,
            )
            retrieved_chunks = retrieval_resp.get("results", [])
            context_text, _ = construct_context_and_sources(retrieved_chunks)
            row.update(
                {
                    "generated_answer": None,
                    "retrieved_context": context_text,
                    "supported_claims": None,
                    "unsupported_claims": None,
                    "uncertain_claims": None,
                    "total_factual_claims": None,
                    "faithfulness_score": None,
                    "refused_correctly": None,
                    "generated_unsupported_claims": None,
                    "invented_sources": None,
                    "generation_latency_s": None,
                    "evaluation_latency_s": None,
                    "error": None,
                }
            )
        else:
            assert active_pipeline is not None and active_evaluator is not None
            row = _evaluate_question_full(
                question_rec=q_rec,
                rag_pipeline=active_pipeline,
                faithfulness_evaluator=active_evaluator,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
            if delay_seconds > 0 and idx < len(target_questions) - 1:
                time.sleep(delay_seconds)

        results.append(row)

        # Incremental checkpoint after every newly evaluated question
        interim_payload = _build_payload(run_config, results, mode, top_k)
        write_results_files(json_path, csv_path, interim_payload)

    final_payload = _build_payload(run_config, results, mode, top_k)
    final_payload["artifacts"] = {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }
    write_results_files(json_path, csv_path, final_payload)
    return final_payload


def _build_payload(
    run_config: dict[str, Any],
    results: list[dict[str, Any]],
    mode: str,
    top_k: int,
) -> dict[str, Any]:
    """Assemble aggregate retrieval and faithfulness summaries alongside rows."""
    retrieval_summary = summarize_retrieval_results(results, top_k=top_k)
    faithfulness_summary = (
        summarize_faithfulness_results(results) if mode == "full" else None
    )
    error_count = sum(1 for r in results if r.get("error") is not None)
    return {
        "run_config": run_config,
        "retrieval_metrics": retrieval_summary,
        "faithfulness_metrics": faithfulness_summary,
        "error_count": error_count,
        "results": results,
    }


def main() -> int:
    """CLI entrypoint for Phase 8 retrieval and full RAG evaluation."""
    parser = argparse.ArgumentParser(
        description="Run RAG Answer Quality Lab evaluation harness (Phase 8)."
    )
    parser.add_argument(
        "--mode",
        choices=["retrieval", "full"],
        default="retrieval",
        help="Evaluation mode: 'retrieval' (no LLM calls) or 'full' (RAG + faithfulness).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_EVAL_TOP_K,
        help=f"Number of chunks to retrieve per query (default: {DEFAULT_EVAL_TOP_K}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of dataset questions to evaluate.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Optional cosine similarity threshold.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Gemini model override for answer generation.",
    )
    parser.add_argument(
        "--eval-model",
        type=str,
        default=None,
        help="Optional separate Gemini model override for faithfulness auditing.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional path to an existing run JSON file to resume.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay in seconds between LLM questions to respect rate limits.",
    )
    parser.add_argument(
        "--compare-top-k",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of Top-K values (e.g. 1 3 5) to run retrieval comparison.",
    )
    args = parser.parse_args()

    try:
        if args.compare_top_k:
            retriever = SemanticRetriever()
            questions = load_test_questions(TEST_QUESTIONS_PATH)
            summaries = compare_top_k_retrieval(
                retriever=retriever,
                questions=questions,
                top_k_values=tuple(args.compare_top_k),
                similarity_threshold=args.threshold,
                limit=args.limit,
            )
            run_id, ts = generate_run_id()
            out_path = EVALUATION_RESULTS_DIR / f"topk_comparison_{run_id}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "timestamp_utc": ts,
                        "embedding_model": retriever.model_name,
                        "comparisons": summaries,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print("=== Top-K Retrieval Comparison ===")
            for s in summaries:
                print(
                    f"Top-K={s['top_k']} | Hit@1={s['hit_at_1']:.4f} | "
                    f"Hit@3={s['hit_at_3']:.4f} | Hit@5={s['hit_at_5']:.4f} | "
                    f"Hit-Rate@K={s['hit_rate']:.4f} | MRR={s['mrr']:.4f} | "
                    f"Avg Latency={s['avg_retrieval_latency_ms']:.2f} ms"
                )
            print(f"Saved comparison JSON: {out_path}")
            return 0

        payload = run_evaluation(
            mode=args.mode,
            top_k=args.top_k,
            limit=args.limit,
            similarity_threshold=args.threshold,
            model_name=args.model,
            eval_model_name=args.eval_model,
            resume_path=args.resume,
            delay_seconds=args.delay,
        )
    except (FileNotFoundError, ValueError, LLMConfigurationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    rm = payload["retrieval_metrics"]
    print(f"=== Evaluation Complete ({args.mode}) ===")
    print(f"Run ID               : {payload['run_config']['run_id']}")
    print(f"Answerable Evaluated : {rm['answerable_evaluated']}")
    print(f"Unanswerable Count   : {rm['unanswerable_separated']}")
    print(f"Hit@1                : {rm['hit_at_1']:.4f}")
    print(f"Hit@3                : {rm['hit_at_3']:.4f}")
    print(f"Hit@5                : {rm['hit_at_5']:.4f}")
    print(f"Hit-Rate@{args.top_k:<12}: {rm['hit_rate']:.4f}")
    print(f"MRR                  : {rm['mrr']:.4f}")
    print(f"Avg Retrieval Latency: {rm['avg_retrieval_latency_ms']:.2f} ms")

    fm = payload.get("faithfulness_metrics")
    if fm is not None:
        print(f"Avg Faithfulness     : {fm['average_faithfulness_score']}")
        print(f"Refusal Accuracy     : {fm['unanswerable_metrics']['refusal_accuracy']}")
        print(f"Unsupported Ans Rate : {fm['unanswerable_metrics']['unsupported_answer_rate']}")

    print(f"Errors               : {payload['error_count']}")
    print(f"JSON Results         : {payload['artifacts']['json_path']}")
    print(f"CSV Results          : {payload['artifacts']['csv_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
