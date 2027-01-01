"""Practice cosine similarity, L2 normalization and two Top-K algorithms."""

import numpy as np

from src.embeddings import get_model


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Compute cosine directly from the dot product and both magnitudes."""
    dot_product = np.dot(vector_a, vector_b)
    mag_a = np.linalg.norm(vector_a)
    mag_b = np.linalg.norm(vector_b)
    if mag_a == 0 or mag_b == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")
    return float(dot_product / (mag_a * mag_b))


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Divide by the L2 norm to get a unit vector."""
    magnitude = np.linalg.norm(vector)
    if magnitude == 0:
        raise ValueError("Cannot normalize a zero vector.")
    return vector / magnitude


def calculate_similarity_scores(
    query_embedding: np.ndarray, code_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute all cosine scores at once, assuming normalized inputs."""
    return query_embedding @ code_embeddings.T


def get_top_k_indices(scores: np.ndarray, k: int = 5) -> np.ndarray:
    """Reference implementation using a full sort."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer.")
    sorted_indices = np.argsort(scores)
    descending = sorted_indices[::-1]
    return descending[:k]


def retrieve_top_k_chunks(
    chunks: list[dict], scores: np.ndarray, k: int = 5,
) -> list[dict]:
    """Map ranked indices back to copies of the source chunks."""
    if len(chunks) != len(scores):
        raise ValueError("Chunk and score counts must match.")

    results = []
    for index in get_top_k_indices(scores, k):
        results.append({**chunks[index], "similarity_score": float(scores[index])})
    return results


def get_top_k_optimized(scores: np.ndarray, k: int = 5) -> np.ndarray:
    """Partition first, then sort only the selected scores."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer.")
    if len(scores) == 0:
        return np.array([], dtype=np.intp)

    k = min(k, len(scores))
    partition_pos = len(scores) - k
    part_indices = np.argpartition(scores, partition_pos)
    top_k_indices = part_indices[partition_pos:]
    sorted_indices = np.argsort(scores[top_k_indices])[::-1]
    return top_k_indices[sorted_indices]


def main() -> None:
    """Compare the manual calculations on a question and two code samples."""
    texts = [
        "How to authenticate a user?",
        "def verify_password(password): return check_password(password)",
        "def sort_array(arr): return sorted(arr)",
    ]
    vectors = get_model().encode(
        texts, normalize_embeddings=False, convert_to_numpy=True
    )
    query, *code = [normalize_vector(vector) for vector in vectors]
    scores = calculate_similarity_scores(query, np.stack(code))
    print("Direct cosine:", cosine_similarity(vectors[0], vectors[1]))
    print("Vectorized scores:", scores)
    print("Full sort:", get_top_k_indices(scores, 1))
    print("Partition:", get_top_k_optimized(scores, 1))
    chunks = [{"content": text} for text in texts[1:]]
    print("Best match:", retrieve_top_k_chunks(chunks, scores, 1))


if __name__ == "__main__":
    main()
