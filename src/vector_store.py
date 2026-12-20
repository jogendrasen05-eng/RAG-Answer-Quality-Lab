"""Phase 4: FAISS vector store creation, persistence, and loading."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.config import (
    CHUNK_METADATA_PATH,
    CHUNKS_PATH,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    INDEX_MANIFEST_PATH,
    PROJECT_ROOT,
)
from src.embeddings import embed_texts, normalize_embeddings


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Create a FAISS inner-product index from 2D float32 embeddings.

    When vectors are L2-normalized, inner product equals cosine similarity.
    """
    arr = np.ascontiguousarray(embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {arr.shape}")

    dimension = arr.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(arr)
    return index


def vector_store_exists(
    index_path: Path = FAISS_INDEX_PATH,
    metadata_path: Path = CHUNK_METADATA_PATH,
    manifest_path: Path = INDEX_MANIFEST_PATH,
) -> bool:
    """Return True if the persisted FAISS index, metadata, and manifest all exist."""
    return (
        index_path.exists()
        and index_path.stat().st_size > 0
        and metadata_path.exists()
        and metadata_path.stat().st_size > 0
        and manifest_path.exists()
        and manifest_path.stat().st_size > 0
    )


def save_vector_store(
    index: faiss.Index,
    chunk_metadata: list[dict[str, Any]],
    model_name: str,
    chunks_source: str = str(CHUNKS_PATH),
    index_path: Path = FAISS_INDEX_PATH,
    metadata_path: Path = CHUNK_METADATA_PATH,
    manifest_path: Path = INDEX_MANIFEST_PATH,
) -> dict[str, Any]:
    """Persist the FAISS index, chunk metadata, and manifest to disk."""
    if index.ntotal != len(chunk_metadata):
        raise ValueError(
            f"Index vector count ({index.ntotal}) does not match "
            f"metadata count ({len(chunk_metadata)})."
        )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))
    metadata_path.write_text(
        json.dumps(chunk_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    try:
        rel_chunks_source = Path(chunks_source).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        rel_chunks_source = str(chunks_source).replace("\\", "/")

    manifest: dict[str, Any] = {
        "embedding_model": model_name,
        "embedding_dimension": int(index.d),
        "total_chunks": int(index.ntotal),
        "similarity_metric": "cosine_similarity_via_inner_product",
        "normalized": True,
        "chunks_source": rel_chunks_source,
        "index_file": index_path.name,
        "metadata_file": metadata_path.name,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def load_vector_store(
    index_path: Path = FAISS_INDEX_PATH,
    metadata_path: Path = CHUNK_METADATA_PATH,
    manifest_path: Path = INDEX_MANIFEST_PATH,
) -> tuple[faiss.Index, list[dict[str, Any]], dict[str, Any]]:
    """Load an existing FAISS index, chunk metadata list, and manifest from disk."""
    missing = [
        str(p) for p in (index_path, metadata_path, manifest_path) if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Vector store files missing: "
            + ", ".join(missing)
            + ". Build the vector store first with: python -m src.vector_store"
        )

    index = faiss.read_index(str(index_path))
    chunk_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not isinstance(chunk_metadata, list):
        raise ValueError(f"Expected JSON list in {metadata_path}")
    if index.ntotal != len(chunk_metadata):
        raise ValueError(
            f"Corrupted vector store: index has {index.ntotal} vectors, "
            f"but metadata has {len(chunk_metadata)} entries."
        )

    return index, chunk_metadata, manifest


def build_and_save_vector_store(
    chunks_path: Path = CHUNKS_PATH,
    model_name: str = EMBEDDING_MODEL_NAME,
    index_path: Path = FAISS_INDEX_PATH,
    metadata_path: Path = CHUNK_METADATA_PATH,
    manifest_path: Path = INDEX_MANIFEST_PATH,
    force_rebuild: bool = False,
    model: Any | None = None,
) -> dict[str, Any]:
    """Build and persist the FAISS vector store, or load it if already present."""
    if not force_rebuild and vector_store_exists(
        index_path=index_path,
        metadata_path=metadata_path,
        manifest_path=manifest_path,
    ):
        index, chunk_metadata, manifest = load_vector_store(
            index_path=index_path,
            metadata_path=metadata_path,
            manifest_path=manifest_path,
        )
        return {
            "rebuilt": False,
            "manifest": manifest,
            "total_chunks": index.ntotal,
            "metadata_count": len(chunk_metadata),
        }

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}. Run Phase 3 (python -m src.chunking) first."
        )

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    texts = [str(chunk["chunk_text"]) for chunk in chunks]
    embeddings = embed_texts(
        texts=texts,
        model_name=model_name,
        normalize=True,
        model=model,
    )
    embeddings = normalize_embeddings(embeddings)
    index = build_faiss_index(embeddings)

    manifest = save_vector_store(
        index=index,
        chunk_metadata=chunks,
        model_name=model_name,
        chunks_source=str(chunks_path),
        index_path=index_path,
        metadata_path=metadata_path,
        manifest_path=manifest_path,
    )
    return {
        "rebuilt": True,
        "manifest": manifest,
        "total_chunks": index.ntotal,
        "metadata_count": len(chunks),
    }


def main() -> int:
    """CLI entrypoint to build or verify the persisted FAISS vector store."""
    parser = argparse.ArgumentParser(
        description="Build or load the persisted FAISS vector store for chunk embeddings."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=EMBEDDING_MODEL_NAME,
        help=f"SentenceTransformer model name (default: {EMBEDDING_MODEL_NAME})",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding the FAISS index even if it already exists.",
    )
    args = parser.parse_args()

    result = build_and_save_vector_store(
        model_name=args.model,
        force_rebuild=args.rebuild,
    )
    manifest = result["manifest"]
    status = "Rebuilt" if result["rebuilt"] else "Loaded existing"

    print(f"=== Phase 4: Vector Store ({status}) ===")
    print(f"Embedding model  : {manifest['embedding_model']}")
    print(f"Vector dimension : {manifest['embedding_dimension']}")
    print(f"Total chunks     : {manifest['total_chunks']}")
    print(f"Metric           : {manifest['similarity_metric']}")
    print(f"FAISS index      : {FAISS_INDEX_PATH}")
    print(f"Chunk metadata   : {CHUNK_METADATA_PATH}")
    print(f"Index manifest   : {INDEX_MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
