import hashlib

def generate_chunk_id(owner, repo_name, file_path, chunk_index):

    owner = owner.lower()
    repo_name = repo_name.lower()

    chunk_id = f"{owner}/{repo_name}/{file_path}#{chunk_index}"

    return chunk_id

def generate_content_hash(content):

    content_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    return content_hash