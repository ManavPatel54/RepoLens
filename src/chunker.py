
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
            "content" : content,
            "start_line" : start_line,
            "end_line" : end_line
        }

        chunks.append(metadata)

        if end_line == len(lines) : 
            break

    return chunks

def chunk_repository(files, lines_per_chunk=50, overlap=10):

    chunk_data = []

    for file in files :

        content = file["content"]

        if not content.strip():
            continue

        chunks = chunk_by_lines(content, lines_per_chunk, overlap)

        for index, chunk in enumerate(chunks):

            data = {
                **chunk,
                "file_path" : file["file_path"],
                "extension" : file["extension"],
                "chunk_index" : index
            }

            chunk_data.append(data)
    return chunk_data