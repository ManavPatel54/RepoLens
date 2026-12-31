from src.utils import generate_chunk_id, generate_content_hash

def chunk_text(text, chunk_size, overlap=0):
    if chunk_size <= 0:
        raise ValueError("Chunk size is invalid")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
        "Overlap must be greater than or equal to 0 "
        "and less than chunk_size"
    )

    chunks = []

    step_size = chunk_size - overlap

    for i in range(0, len(text), step_size):
        chunk = text[i : i + chunk_size]
        chunks.append(chunk)

        if i + chunk_size >= len(text) :
            break

    return chunks

def chunk_by_lines(text, lines_per_chunk, overlap=0):

    if lines_per_chunk <= 0:
            raise ValueError("Chunk size is invalid")
    
    if overlap < 0 or overlap >= lines_per_chunk:
        raise ValueError(
        "Overlap must be greater than or equal to 0 "
        "and less than lines_per_chunk"
    )

    lines = text.splitlines(keepends = True)

    chunks = []

    step_size = lines_per_chunk - overlap

    for i in range(0, len(lines), step_size):

        content = "".join(lines[i : i + lines_per_chunk])

        start_line = i + 1
        end_line = min(i + lines_per_chunk, len(lines))

        metadata = {
            "start_line" : start_line,
            "end_line" : end_line,
            "content" : content
        }

        chunks.append(metadata)

        if end_line == len(lines) : 
            break

    return chunks

def chunk_repository(files, owner, repo_name, lines_per_chunk=50, overlap=10):

    chunk_data = []

    for file in files :

        content = file["content"]

        if not content.strip():
            continue

        chunks = chunk_by_lines(content, lines_per_chunk, overlap)

        for index, chunk in enumerate(chunks):

            chunk_id = generate_chunk_id(owner, repo_name, file["file_path"], index)
            content_hash = generate_content_hash(chunk["content"])

            data = {
                "chunk_id" : chunk_id,
                "content_hash": content_hash,
                "owner" : owner,
                "repo_name" : repo_name,
                "file_path" : file["file_path"],
                "extension" : file["extension"],
                "chunk_index" : index,
                **chunk
            }

            chunk_data.append(data)

    return chunk_data

from src.embeddings import count_tokens


def find_chunk_end(lines, start, tokenizer, max_tokens):

    if max_tokens <= 0:
        raise ValueError("Maximum tokens must be greater than zero")

    if start < 0 or start > len(lines):
        raise ValueError("Invalid starting index")

    end = start

    while end < len(lines):

        candidate = "".join(lines[start:end + 1])

        token_count = count_tokens(candidate, tokenizer)

        if token_count > max_tokens:
            break

        end += 1

    return end