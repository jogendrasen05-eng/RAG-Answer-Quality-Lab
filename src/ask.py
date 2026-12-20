"""Phase 6: Command-line interface for grounded RAG question answering."""

import argparse
import sys

from src.config import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K
from src.llm_client import LLMConfigurationError, LLMGenerationError
from src.rag_pipeline import RAGPipeline


def main() -> int:
    """Run a grounded RAG question-answering query from the command line."""
    parser = argparse.ArgumentParser(
        description="Ask a Machine Learning question using the grounded RAG pipeline."
    )
    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Natural-language Machine Learning question.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Optional minimum similarity threshold (disabled by default).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Gemini model override (defaults to GEMINI_MODEL or gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Display the full retrieved context passed to the LLM.",
    )
    args = parser.parse_args()

    if not args.question.strip():
        print("Error: --question must not be empty.", file=sys.stderr)
        return 1
    if args.top_k <= 0:
        print(f"Error: --top-k must be > 0, got {args.top_k}.", file=sys.stderr)
        return 1

    try:
        pipeline = RAGPipeline(model_name=args.model)
        result = pipeline.answer_question(
            question=args.question,
            top_k=args.top_k,
            similarity_threshold=args.threshold,
        )
    except (FileNotFoundError, ValueError, LLMConfigurationError, LLMGenerationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=== RAG Answer Quality Lab ===")
    print(f"Question          : {result['question']}")
    print(f"Model             : {result['model_name']}")
    print(f"Retrieval Latency : {result['retrieval_latency']:.4f} s")
    print(f"Generation Latency: {result['generation_latency']:.4f} s")
    print(f"Total Latency     : {result['total_latency']:.4f} s")
    print()
    print("--- Grounded Answer ---")
    print(result["answer"])
    print()

    if result["sources"]:
        print("--- Retrieved Sources ---")
        for src in result["sources"]:
            print(
                f"[{src['citation_id']}] {src['source_filename']} "
                f"(chunk={src['chunk_id']}, score={src['similarity_score']:.4f}, "
                f"topic={src['topic']})"
            )
    else:
        print("--- Retrieved Sources ---")
        print("None (no chunks met retrieval criteria).")

    validation = result["citation_validation"]
    if not validation["is_valid"]:
        print(
            f"\nWarning: Invalid/unmapped citation IDs detected in answer: "
            f"{validation['invalid_citations']}"
        )

    if args.show_context and result["context_text"]:
        print("\n--- Full Retrieved Context ---")
        print(result["context_text"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
