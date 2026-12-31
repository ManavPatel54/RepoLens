from src.chunker import find_chunk_end
from src.embeddings import count_tokens
from src.utils import generate_chunk_id, generate_content_hash


def _split_long_line(text, tokenizer, max_tokens):
    """Yield exact pieces of a single line, checking every piece before use."""
    if count_tokens(text, tokenizer) <= max_tokens:
        yield text
        return

    if len(text) <= 1:
        raise ValueError("The token budget cannot fit one character.")

    middle = len(text) // 2
    space = text.rfind(" ", middle // 2, middle)
    cut = space + 1 if space >= 0 else middle

    yield from _split_long_line(text[:cut], tokenizer, max_tokens)
    yield from _split_long_line(text[cut:], tokenizer, max_tokens)


def chunk_by_tokens(text, tokenizer, max_tokens, overlap_lines=5):
    """Group complete lines, with up to overlap_lines shared lines per chunk."""
    if max_tokens <= 0 or overlap_lines < 0:
        raise ValueError("max_tokens must be positive and overlap_lines nonnegative.")

    lines = text.splitlines(keepends=True)
    chunks = []
    start = 0
    covered = 0  # First line index that still needs to be included.

    while covered < len(lines):
        end = find_chunk_end(lines, start, tokenizer, max_tokens)

        # Drop one shared line and retry if the chunk adds no new lines.
        if start < covered and end <= covered:
            start += 1
            continue

        if end == start:
            # This line exceeds the limit even on its own. Every fragment
            # keeps the same line number and gets a separate chunk ID later.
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


def chunk_repository_by_tokens(files, owner, repo_name, tokenizer, max_tokens,
                               overlap_lines=5):
    """Produce the same flat records as RepoLens's original chunk_repository."""
    records = []
    for file in files:
        if not file["content"].strip():
            continue

        chunks = chunk_by_tokens(
            file["content"], tokenizer, max_tokens, overlap_lines
        )
        for index, chunk in enumerate(chunks):
            records.append({
                **chunk,
                "owner": owner,
                "repo_name": repo_name,
                "file_path": file["file_path"],
                "extension": file["extension"],
                "chunk_index": index,
                "chunk_id": generate_chunk_id(
                    owner, repo_name, file["file_path"], index
                ),
                "content_hash": generate_content_hash(chunk["content"]),
            })

    return records


def _check_cached_requests():
    """From the RepoLens project root, run python -m src.token_chunker."""
    from pathlib import Path

    from sentence_transformers import SentenceTransformer
    from src.loader import load_repository

    path = Path("repositories/psf/requests")
    if not path.is_dir():
        raise FileNotFoundError(f"Run from the project root with {path} cached.")

    files = load_repository(path)
    if not files:
        raise ValueError("The loader found no files in the cached repository.")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    tokenizer = model.tokenizer
    limit = model.max_seq_length
    chunks = chunk_repository_by_tokens(files, "psf", "requests", tokenizer, limit)
    if not chunks:
        raise ValueError("The loader found no nonblank content to chunk.")

    counts = [count_tokens(chunk["content"], tokenizer) for chunk in chunks]
    oversized = sum(count > limit for count in counts)
    unique = len({chunk["chunk_id"] for chunk in chunks})
    print(f"Files: {len(files)} | Chunks: {len(chunks)} | Unique IDs: {unique}")
    print(f"Limit: {limit} | Maximum: {max(counts)} | Oversized: {oversized}")
    print(f"Extra-long line fragments: {sum('part_index' in c for c in chunks)}")
    for chunk, count in zip(chunks, counts):
        if chunk["file_path"] == "HISTORY.md" and chunk["chunk_index"] < 2:
            print(f"{chunk['chunk_id']} | Lines {chunk['start_line']}-"
                  f"{chunk['end_line']} | {count} tokens")

    if oversized or unique != len(chunks):
        raise ValueError("Inspect the oversized chunks or duplicate IDs above.")

    # A tiny budget forces the fallback even if the repository has no long lines.
    sample = "    return " + "user + " * 40 + "0\n"
    parts = chunk_by_tokens(sample, tokenizer, min(limit, 16))
    if (len(parts) < 2 or "".join(p["content"] for p in parts) != sample
            or any(count_tokens(p["content"], tokenizer) > min(limit, 16)
                   for p in parts)):
        raise ValueError("The long-line preservation check failed.")
    print("Token limits, unique IDs and long-line preservation passed.")


if __name__ == "__main__":
    _check_cached_requests()
