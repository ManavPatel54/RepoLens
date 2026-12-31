import numpy as np
# from sentence_transformers import SentenceTransformer
# import torch

# device = "cuda" if torch.cuda.is_available() else "cpu"

# model = SentenceTransformer(
#     "all-MiniLM-L6-v2",
#     device=device
# )

def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    mag_a = np.linalg.norm(vector_a)
    mag_b = np.linalg.norm(vector_b)

    if mag_a == 0 or mag_b == 0:
        raise ValueError(
            "Cosine similarity is undefined for zero vectors"
        )

    similarity_score = dot_product / (mag_a * mag_b)

    return similarity_score

# texts = [
#     "How to authenticate a user?",
#     "def verify_password(password): return check_password(password)",
#     "def sort_array(arr): return sorted(arr)"
# ]

# embeddings = model.encode(
#     texts, 
#     normalize_embeddings=True
# )

def normalize_vector(vector):
    mag = np.linalg.norm(vector)

    if mag == 0 :
        raise ValueError(
            "Cosine similarity is undefined for zero vectors"
        )

    return (vector / mag)

def calculate_similarity_scores(query_embedding, code_embeddings):

    mat_mul = query_embedding @ code_embeddings.T

    return mat_mul

def get_top_k_indices(scores, k=5):

    if k<=0:
        raise ValueError("K should be greater than zero")

    sorted_ind = np.argsort(scores)

    reverse = sorted_ind[::-1]

    first_k = reverse[:k]

    return first_k

def retrieve_top_k_chunks(chunks, scores, k=5):

    if len(chunks)!=len(scores):
        raise ValueError("Can't retrieve because chunks and scores mismatched")

    top_k_indices = get_top_k_indices(scores, k)

    results = []

    for index in top_k_indices:

        data = {
            **chunks[index],
            "similarity_score" : float(scores[index])
        }

        results.append(data)

    return results

def get_top_k_optimized(scores, k=5):

    if k <= 0:
        raise ValueError("K should be greater than zero")

    if len(scores) == 0:
        return np.array([], dtype=np.intp)

    k = min(k, len(scores))

    partition_pos = len(scores) - k

    part_indices = np.argpartition(scores, partition_pos)

    top_k_indices = part_indices[partition_pos:]

    sorted_indices = np.argsort(scores[top_k_indices])[::-1]

    top_indices = top_k_indices[sorted_indices]

    return top_indices