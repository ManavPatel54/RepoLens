"""Shared chunk metadata and result formatting."""

import hashlib


def generate_chunk_id(
    owner: str, repo_name: str, file_path: str, chunk_index: int,
) -> str:
    """Identify a position in a repository, retaining case in the source path."""
    return f"{owner.lower()}/{repo_name.lower()}/{file_path}#{chunk_index}"


def generate_content_hash(content: str) -> str:
    """Hash the exact UTF-8 text, including indentation and line endings."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def display_results(query: str, results: list[dict]) -> None:
    """Show short previews, letting the terminal handle line endings."""
    print(f"\nQuestion: {query}")
    for rank, result in enumerate(results, start=1):
        print(
            f"\n{rank}. {result['file_path']} "
            f"(lines {result['start_line']}-{result['end_line']}) "
            f"score={result['similarity_score']:.4f}"
        )
        print(result["content"].replace("\r\n", "\n").replace("\r", "\n")[:300])


def build_chunk_record(
    file: dict, owner: str, repo_name: str, index: int, chunk: dict
) -> dict:
    """Attach the same source and identity fields to either kind of chunk."""
    path = file["file_path"]
    return {
        **chunk,
        "owner": owner,
        "repo_name": repo_name,
        "file_path": path,
        "extension": file["extension"],
        "chunk_index": index,
        "chunk_id": generate_chunk_id(owner, repo_name, path, index),
        "content_hash": generate_content_hash(chunk["content"]),
    }
