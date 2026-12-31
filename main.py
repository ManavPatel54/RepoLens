import torch
from sentence_transformers import SentenceTransformer

from src.github_loader import clone_repository, repository_key
from src.loader import load_repository
from src.chunker import chunk_repository
from src.embeddings import analyze_chunk_tokens
from src.token_chunker import chunk_repository_by_tokens
from src.vector_search import run_demo

device = "cuda" if torch.cuda.is_available() else "cpu"

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device=device
)

print("Using device:", model.device)
print("Model token limit:", model.max_seq_length)

repo_url = "https://github.com/psf/requests"

repo_path = clone_repository(repo_url)

owner, repo_name = repository_key(repo_url)

files = load_repository(repo_path)

print("Total files:", len(files))

chunks = chunk_repository_by_tokens(
    files,
    owner,
    repo_name,
    model.tokenizer,
    model.max_seq_length,
    overlap_lines=5
)

print("Total chunks:", len(chunks))

stats = analyze_chunk_tokens(
    chunks,
    model.tokenizer,
    model.max_seq_length
)

print("\n----- Token Analysis -----")

print("Total chunks:", stats["total_chunks"])
print("Total tokens:", stats["total_tokens"])
print("Minimum tokens:", stats["min_tokens"])
print("Maximum tokens:", stats["max_tokens"])
print(f"Average tokens: {stats['avg_tokens']:.2f}")
print("Oversized chunks:", stats["oversized_count"])
print(f"Oversized percentage: {stats['oversized_percentage']:.2f}%")

print("\n----- Oversized Chunks -----")

for chunk in stats["oversized_chunks"][:10]:
    print("Chunk ID:", chunk["chunk_id"])
    print("Token count:", chunk["token_count"])
    print("--------------------------")


from src.chunker import find_chunk_end
from src.embeddings import count_tokens

for file in files:

    if file["file_path"] == "HISTORY.md":

        lines = file["content"].splitlines(keepends=True)

        end = find_chunk_end(
            lines,
            0,
            model.tokenizer,
            model.max_seq_length
        )

        content = "".join(lines[:end])

        print("File:", file["file_path"])
        print("Start line:", 1)
        print("End line:", end)
        print("Total lines:", end)
        print("Token count:", count_tokens(content, model.tokenizer))

        if end < len(lines):

            next_content = "".join(lines[:end + 1])

            print(
                "Tokens after adding next line:",
                count_tokens(next_content, model.tokenizer)
            )

        break


print("\n----- Embedding Generation -----")

embeddings = run_demo(
    chunks,
    model,
    batch_size=32
)