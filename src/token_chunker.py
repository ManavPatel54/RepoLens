"""Token-aware source chunks with adaptive line overlap."""

from collections.abc import Iterator

from src.chunker import find_chunk_end
from src.config import OVERLAP_LINES
from src.embeddings import count_tokens
from src.utils import build_chunk_record


def _split_long_line(text: str, tokenizer, max_tokens: int) -> Iterator[str]:
    """Split an overflowing line at a nearby space or a character midpoint."""
    if len(text) <= 1:
        raise ValueError("The token budget cannot fit one character.")

    middle = len(text) // 2
    space = text.rfind(" ", middle // 2, middle)
    cut = space + 1 if space >= 0 else middle

    # The parent was already measured. Only check the two smaller pieces.
    for part in (text[:cut], text[cut:]):
        if count_tokens(part, tokenizer) <= max_tokens:
            yield part
        else:
            yield from _split_long_line(part, tokenizer, max_tokens)


def chunk_by_tokens(
    text: str, tokenizer, max_tokens: int, overlap_lines: int = OVERLAP_LINES,
) -> list[dict]:
    """Keep full lines where possible and always include new source text."""
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")
    if type(overlap_lines) is not int or overlap_lines < 0:
        raise ValueError("overlap_lines must be a nonnegative integer.")

    lines = text.splitlines(keepends=True)
    chunks = []
    start = 0
    covered = 0  # Index of the first line that has not appeared yet.

    while covered < len(lines):
        end = find_chunk_end(lines, start, tokenizer, max_tokens)
        if start < covered and end <= covered:
            # Drop a shared line and retry instead of emitting only overlap.
            start += 1
            continue

        if end == start:
            parts = _split_long_line(lines[start], tokenizer, max_tokens)
            for part_index, part in enumerate(parts):
                chunks.append({
                    "content": part,
                    "start_line": start + 1,
                    "end_line": start + 1,
                    "part_index": part_index,
                })
            start += 1
            covered = start
            continue

        chunks.append({
            "content": "".join(lines[start:end]),
            "start_line": start + 1,
            "end_line": end,
        })
        covered = end
        start = max(start + 1, end - overlap_lines)

    return chunks


def chunk_repository_by_tokens(
    files: list[dict], owner: str, repo_name: str, tokenizer,
    max_tokens: int, overlap_lines: int = OVERLAP_LINES,
) -> list[dict]:
    """Chunk nonblank sources using the embedding model's token budget."""
    records = []
    for file in files:
        if not file["content"].strip():
            continue
        chunks = chunk_by_tokens(file["content"], tokenizer, max_tokens, overlap_lines)
        for index, chunk in enumerate(chunks):
            records.append(build_chunk_record(file, owner, repo_name, index, chunk))
    return records
