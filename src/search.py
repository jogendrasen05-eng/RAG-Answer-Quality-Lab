"""Phase 5: Command-line interface for semantic chunk retrieval."""

import argparse
import sys

from src.config import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K
from src.retriever import SemanticRetriever


def _truncate_preview(text: str, max_chars: int = 240) -> str:
    """Return a single-line preview of retrieved chunk text."""
    single_line = " ".join(text.split())
    if len(single_line) <= max_chars:
        return single_line
    return single_line[: max_chars - 3].rstrip() + "..."


def main() -> int:
    """Execute semantic search from the command line and display results."""
    parser = argparse.ArgumentParser(
        description="Search the RAG Answer Quality Lab FAISS vector store."
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Natural-language Machine Learning question to search for.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top chunks to retrieve (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Optional minimum cosine similarity threshold (disabled by default).",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="Maximum characters to show in the text preview (default: 240).",
    )
    args = parser.parse_args()

    if not args.query.strip():
        print("Error: --query must not be empty.", file=sys.stderr)
        return 1
    if args.top_k <= 0:
        print(f"Error: --top-k must be a positive integer, got {args.top_k}.", file=sys.stderr)
        return 1

    try:
        retriever = SemanticRetriever()
        response = retriever.retrieve(
            query=args.query,
            top_k=args.top_k,
            similarity_threshold=args.threshold,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=== Semantic Retrieval Results ===")
    print(f"Question       : {response['query']}")
    print(f"Embedding Model: {response['embedding_model']}")
    print(f"Indexed Chunks : {response['total_indexed_chunks']}")
    print(f"Top-K          : {response['top_k']}")
    print(f"Threshold      : {response['similarity_threshold']}")
    print(f"Retrieval Time : {response['latency_ms']:.2f} ms")
    print()

    if response["no_relevant_results"]:
        print(
            "No results met the similarity threshold. "
            "(Note: cosine similarity scores are not confidence probabilities.)"
        )
        return 0

    for item in response["results"]:
        print(
            f"[Rank {item['rank']}] Score: {item['similarity_score']:.4f} | "
            f"Source: {item['source_filename']} | Chunk: {item['chunk_id']}"
        )
        print(f"  Topic  : {item['topic']}")
        print(f"  Preview: {_truncate_preview(item['chunk_text'], args.preview_chars)}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
