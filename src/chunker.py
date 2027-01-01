"""Fixed-size, overlapping and line-based chunking helpers."""

from collections.abc import Iterator

from src.embeddings import count_tokens
from src.utils import build_chunk_record


def _windows(length: int, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Yield half-open ranges, stopping once a window covers the tail."""
    if type(size) is not int or size <= 0:
        raise ValueError("Chunk size must be a positive integer.")
    if type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Overlap must be an integer from zero to size - 1.")

    for start in range(0, length, size - overlap):
        end = min(start + size, length)
        yield start, end
        if end == length:
            break


def chunk_text(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Split by character count, optionally sharing characters between chunks."""
    return [text[a:b] for a, b in _windows(len(text), chunk_size, overlap)]


def chunk_by_lines(text: str, lines_per_chunk: int, overlap: int = 0) -> list[dict]:
    """Return source ranges with one-based, inclusive line numbers."""
    lines = text.splitlines(keepends=True)
    return [
        {
            "start_line": start + 1,
            "end_line": end,
            "content": "".join(lines[start:end]),
        }
        for start, end in _windows(len(lines), lines_per_chunk, overlap)
    ]


def chunk_repository(
    files: list[dict], owner: str, repo_name: str,
    lines_per_chunk: int = 50, overlap: int = 10,
) -> list[dict]:
    """Chunk nonblank files by line count."""
    records = []
    for file in files:
        if not file["content"].strip():
            continue
        chunks = chunk_by_lines(file["content"], lines_per_chunk, overlap)
        for index, chunk in enumerate(chunks):
            records.append(build_chunk_record(file, owner, repo_name, index, chunk))
    return records


def find_chunk_end(lines: list[str], start: int, tokenizer, max_tokens: int) -> int:
    """Find an exclusive end, or return start if the first line cannot fit."""
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("Maximum tokens must be a positive integer.")
    if type(start) is not int or not 0 <= start <= len(lines):
        raise ValueError("Invalid starting index.")

    # MiniLM splits words at newlines. Adding complete lines cannot reduce
    # its token count. Double the span, then bisect the first failing range.
    end = start
    span = 1
    while end < len(lines):
        probe = min(start + span, len(lines))
        if count_tokens("".join(lines[start:probe]), tokenizer) > max_tokens:
            break
        end = probe
        span *= 2
    else:
        return end

    while probe - end > 1:
        middle = (end + probe) // 2
        if count_tokens("".join(lines[start:middle]), tokenizer) <= max_tokens:
            end = middle
        else:
            probe = middle
    return end
