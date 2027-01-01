"""In-memory semantic retrieval using normalized NumPy vectors."""

import numpy as np

from src.config import BATCH_SIZE, TOP_K
from src.embeddings import count_tokens


def _validate_matrix(vectors: np.ndarray, rows: int) -> None:
    """A dot product equals cosine similarity only for unit vectors."""
    if vectors.ndim != 2 or len(vectors) != rows:
        raise ValueError("Expected one embedding row per input.")
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain NaN or infinite values.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Every embedding must have unit length.")


def _encode(texts: list[str], model, batch_size: int, show_progress: bool) -> np.ndarray:
    """Apply identical encoding and normalization to source text and questions."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    _validate_matrix(vectors, len(texts))
    return vectors


def generate_embeddings(
    chunks: list[dict], model, batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Validate token lengths before encoding row i from chunks[i]."""
    if not chunks:
        raise ValueError("No chunks to embed. Check the loader and chunker.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    texts = []
    for chunk in chunks:
        text = chunk["content"]
        length = count_tokens(text, model.tokenizer)
        if length > model.max_seq_length:
            raise ValueError(
                f"{chunk['chunk_id']} has {length} tokens. "
                f"The model limit is {model.max_seq_length}."
            )
        texts.append(text)

    return _encode(texts, model, batch_size, show_progress=True)


def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Select the best scores and break ties by original source order."""
    k = min(k, len(scores))
    split = len(scores) - k
    candidates = np.argpartition(scores, split)[split:]
    # Partitioning can choose arbitrary entries among ties at the cutoff.
    cutoff = scores[candidates].min()
    higher = candidates[scores[candidates] > cutoff]
    tied = np.flatnonzero(scores == cutoff)[:k - len(higher)]
    selected = np.concatenate((higher, tied))
    return selected[np.lexsort((selected, -scores[selected]))]


def search_chunks(
    query: str, chunks: list[dict], embeddings: np.ndarray, model, k: int = TOP_K,
) -> list[dict]:
    """Return ranked copies so each score belongs only to the current query."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer.")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Enter a nonempty question.")
    _validate_matrix(embeddings, len(chunks))
    if not chunks:
        return []
    if count_tokens(query, model.tokenizer) > model.max_seq_length:
        raise ValueError("The question exceeds the model token limit.")

    query_vector = _encode([query], model, 1, show_progress=False)[0]
    if embeddings.shape[1] != len(query_vector):
        raise ValueError("Use the same model for chunks and queries.")

    scores = embeddings @ query_vector
    return [
        {**chunks[i], "similarity_score": float(scores[i])}
        for i in _top_indices(scores, k)
    ]
