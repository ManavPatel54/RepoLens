"""Run the Phase 1–4 RepoLens retrieval pipeline."""

import argparse

from src.config import DEFAULT_QUERY, DEFAULT_REPO_URL
from src.embeddings import get_model
from src.github_loader import clone_repository, repository_key
from src.loader import load_repository
from src.token_chunker import chunk_repository_by_tokens
from src.utils import display_results
from src.vector_search import generate_embeddings, search_chunks


def main() -> None:
    """Load a repository, embed its chunks and print matching source passages."""
    parser = argparse.ArgumentParser(description="Search a GitHub repository.")
    parser.add_argument(
        "url", nargs="?", default=DEFAULT_REPO_URL, help="GitHub HTTPS URL"
    )
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Question to search for")
    args = parser.parse_args()

    if not args.query.strip():
        parser.error("Enter a nonempty question.")

    try:
        owner, name = repository_key(args.url)
        print(f"Loading {owner}/{name}...")
        files = load_repository(clone_repository(args.url))
        print(f"Loaded {len(files)} supported files.")
        if not any(file["content"].strip() for file in files):
            raise ValueError("No nonblank supported source files found.")

        model = get_model()
        print(f"Using {model.device} with a {model.max_seq_length}-token limit.")
        chunks = chunk_repository_by_tokens(
            files, owner, name, model.tokenizer, model.max_seq_length
        )
        print(f"Validating and embedding {len(chunks)} chunks...")
        embeddings = generate_embeddings(chunks, model)
        results = search_chunks(args.query, chunks, embeddings, model)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"RepoLens: {error}\n")

    display_results(args.query, results)


if __name__ == "__main__":
    main()
