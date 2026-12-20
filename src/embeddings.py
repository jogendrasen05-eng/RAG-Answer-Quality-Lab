"""Phase 4: Embedding generation and L2 normalization using Sentence Transformers."""

from typing import Any

import numpy as np

from src.config import EMBEDDING_MODEL_NAME

# In-memory cache so repeated queries reuse the loaded embedding model
_MODEL_CACHE: dict[str, Any] = {}


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Load and cache a SentenceTransformer embedding model.

    Args:
        model_name: Hugging Face / Sentence Transformers model identifier.

    Returns:
        Loaded SentenceTransformer instance.
    """
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        # Try local Hugging Face cache first so repeated CLI/UI runs don't stall on network checks
        try:
            _MODEL_CACHE[model_name] = SentenceTransformer(
                model_name, local_files_only=True
            )
        except Exception:
            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embedding vectors safely as float32.

    Zero-norm rows are left as zeros rather than producing NaNs.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm > 0.0 else arr
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


def embed_texts(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL_NAME,
    normalize: bool = True,
    batch_size: int = 32,
    model: Any | None = None,
) -> np.ndarray:
    """Generate embeddings for a list of text passages.

    Args:
        texts: Non-empty list of strings to embed.
        model_name: SentenceTransformer model name if ``model`` is not supplied.
        normalize: Whether to L2-normalize the resulting vectors.
        batch_size: Batch size passed to ``model.encode``.
        model: Optional pre-loaded embedding model instance.

    Returns:
        2D float32 NumPy array of shape ``(len(texts), embedding_dim)``.
    """
    if not texts:
        raise ValueError("texts must be a non-empty list.")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("All entries in texts must be non-empty strings.")

    encoder = model if model is not None else load_embedding_model(model_name)
    raw = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return normalize_embeddings(arr) if normalize else arr


def embed_query(
    query: str,
    model_name: str = EMBEDDING_MODEL_NAME,
    normalize: bool = True,
    model: Any | None = None,
) -> np.ndarray:
    """Generate a 2D ``(1, dim)`` embedding vector for a single search query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    return embed_texts(
        texts=[query.strip()],
        model_name=model_name,
        normalize=normalize,
        batch_size=1,
        model=model,
    )
