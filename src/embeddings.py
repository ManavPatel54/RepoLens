"""Lazy sentence encoder and exact, untruncated token counts."""

from functools import cache
from typing import TYPE_CHECKING

from src.config import MODEL_NAME

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@cache
def get_model() -> "SentenceTransformer":
    """Load a single encoder on first use, preferring CUDA when available."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(MODEL_NAME, device=device)


def count_tokens(text: str, tokenizer) -> int:
    """Measure actual input length including special tokens, even above the limit."""
    encoded = tokenizer(
        text,
        truncation=False,
        add_special_tokens=True,
        verbose=False,  # Oversized candidates are expected during measurement.
    )
    return len(encoded["input_ids"])


def analyze_chunk_tokens(chunks: list[dict], tokenizer, max_tokens: int) -> dict:
    """Summarize token counts and identify chunks that would be truncated."""
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")

    counts = []
    oversized = []
    for chunk in chunks:
        length = count_tokens(chunk["content"], tokenizer)
        counts.append(length)
        if length > max_tokens:
            oversized.append({"chunk_id": chunk["chunk_id"], "token_count": length})

    total = sum(counts)
    size = len(counts)
    return {
        "total_chunks": size,
        "total_tokens": total,
        "min_tokens": min(counts, default=0),
        "max_tokens": max(counts, default=0),
        "avg_tokens": total / size if size else 0,
        "oversized_count": len(oversized),
        "oversized_chunks": oversized,
        "oversized_percentage": len(oversized) * 100 / size if size else 0,
    }
