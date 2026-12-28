from src.github_loader import clone_repository
from src.loader import load_repository
from src.chunker import chunk_repository

repo_url = "https://github.com/psf/requests"

try:
    repo_path = clone_repository(repo_url)

    files = load_repository(repo_path)

    chunks = chunk_repository(files)

    print("Total files:", len(files))
    print("Total chunks:", len(chunks))

    for chunk in chunks[:5]:

        print("File:", chunk["file_path"])
        print("Extension:", chunk["extension"])
        print("Chunk index:", chunk["chunk_index"])
        print("Start line:", chunk["start_line"])
        print("End line:", chunk["end_line"])
        print("Content length:", len(chunk["content"]))

        print("------------------------")

except ValueError as error:
    print("Validation error:", error)

except FileExistsError as error:
    print("Repository conflict:", error)

except RuntimeError as error:
    print("Cloning error:", error)