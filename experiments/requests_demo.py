"""Validate token boundaries and retrieval on the existing Requests checkout."""

import numpy as np

from src.chunker import find_chunk_end
from src.config import BATCH_SIZE, DEFAULT_QUERY, DEFAULT_REPO_URL, REPOSITORIES_DIR
from src.embeddings import analyze_chunk_tokens, count_tokens, get_model
from src.github_loader import is_same_repository, is_valid_repository, repository_key
from src.loader import load_repository
from src.token_chunker import chunk_by_tokens, chunk_repository_by_tokens
from src.utils import display_results
from src.vector_search import generate_embeddings, search_chunks


def find_chunk_end_linear(
    lines: list[str], start: int, tokenizer, max_tokens: int,
) -> int:
    """Original one-line-at-a-time search for comparison with binary search."""
    end = start
    while end < len(lines):
        candidate = "".join(lines[start:end + 1])
        if count_tokens(candidate, tokenizer) > max_tokens:
            break
        end += 1
    return end


def run_demo(chunks: list[dict], model, batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Show matrix size and the first few matching passages."""
    embeddings = generate_embeddings(chunks, model, batch_size)
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Matrix size: {embeddings.nbytes / 1024**2:.2f} MiB")
    print("All rows are finite and normalized.")
    results = search_chunks(DEFAULT_QUERY, chunks, embeddings, model)
    display_results(DEFAULT_QUERY, results)
    return embeddings


def _check_long_line(tokenizer, limit: int) -> None:
    """Force fragmentation even when the repository has no oversized lines."""
    sample = "    return " + "user + " * 40 + "0\n"
    budget = min(limit, 16)
    parts = chunk_by_tokens(sample, tokenizer, budget)
    if (
        len(parts) < 2
        or "".join(p["content"] for p in parts) != sample
        or any(count_tokens(p["content"], tokenizer) > budget for p in parts)
    ):
        raise ValueError("The long-line preservation check failed.")
    print("Long-line preservation passed.")


def _check_cached_requests() -> None:
    """Read the local cache without cloning or updating it."""
    owner, name = repository_key(DEFAULT_REPO_URL)
    path = REPOSITORIES_DIR / owner / name
    if not is_valid_repository(path) or not is_same_repository(path, DEFAULT_REPO_URL):
        raise FileNotFoundError(f"Expected {owner}/{name} at {path}.")

    files = load_repository(path)
    model = get_model()
    tokenizer = model.tokenizer
    limit = model.max_seq_length
    chunks = chunk_repository_by_tokens(files, owner, name, tokenizer, limit)
    if not chunks:
        raise ValueError("No nonblank content found.")

    stats = analyze_chunk_tokens(chunks, tokenizer, limit)
    unique = len({chunk["chunk_id"] for chunk in chunks})
    print(f"Files: {len(files)} | Chunks: {len(chunks)} | Unique IDs: {unique}")
    print(f"Device: {model.device} | Limit: {limit} | Tokens: {stats['total_tokens']}")
    print(f"Min: {stats['min_tokens']} | Max: {stats['max_tokens']} | "
          f"Average: {stats['avg_tokens']:.2f} | Oversized: {stats['oversized_count']}")
    print(f"Extra-long line fragments: {sum('part_index' in c for c in chunks)}")
    if stats["oversized_count"] or unique != len(chunks):
        raise ValueError("Found oversized chunks or duplicate IDs.")

    for file in files:
        if file["file_path"] == "HISTORY.md":
            lines = file["content"].splitlines(keepends=True)
            end = find_chunk_end(lines, 0, tokenizer, limit)
            if end != find_chunk_end_linear(lines, 0, tokenizer, limit):
                raise ValueError("Boundary differs from the original linear search.")
            length = count_tokens("".join(lines[:end]), tokenizer)
            print(f"HISTORY.md lines 1-{end}: {length} tokens")
            if end < len(lines):
                candidate = "".join(lines[:end + 1])
                print("With next line:", count_tokens(candidate, tokenizer))
            break

    _check_long_line(tokenizer, limit)
    run_demo(chunks, model)


if __name__ == "__main__":
    _check_cached_requests()
