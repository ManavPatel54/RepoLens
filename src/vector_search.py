import numpy as np

from src.embeddings import count_tokens


def _encode(texts, model, batch_size, show_progress):
    """Use the same encoder and normalization for both source code and questions."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2 or len(vectors) != len(texts):
        raise ValueError("Expected one embedding row per input.")

    if not np.isfinite(vectors).all():
        raise ValueError("The model returned NaN or infinite values.")

    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Every embedding must have unit length.")

    return vectors


def generate_embeddings(chunks, model, batch_size=32):
    """Return a normalized matrix whose row i represents chunks[i]."""
    if not chunks:
        raise ValueError("No chunks to embed. Check the loader and chunker.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    texts = []
    for chunk in chunks:
        text = chunk["content"]
        length = count_tokens(text, model.tokenizer)
        if length > model.max_seq_length:
            raise ValueError(
                f"{chunk['chunk_id']} has {length} tokens. "
                f"The model limit is {model.max_seq_length}."
            )
        texts.append(text)

    return _encode(texts, model, batch_size, show_progress=True)


def search_chunks(query, chunks, embeddings, model, k=3):
    """Rank the original chunks. Keep the query score separate from stored data."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not query.strip():
        raise ValueError("Enter a nonempty question.")
    if embeddings.ndim != 2 or len(chunks) != len(embeddings):
        raise ValueError("The embedding matrix must have one row per chunk.")
    if not chunks:
        return []
    if count_tokens(query, model.tokenizer) > model.max_seq_length:
        raise ValueError("The question exceeds the model token limit.")

    query_vector = _encode([query], model, 1, show_progress=False)[0]
    if embeddings.shape[1] != len(query_vector):
        raise ValueError("Use the same model for chunks and queries.")

    # With normalized vectors a dot product gives cosine similarity.
    scores = embeddings @ query_vector
    k = min(k, len(scores))
    split = len(scores) - k
    candidates = np.argpartition(scores, split)[split:]
    ranked = candidates[np.argsort(scores[candidates])[::-1]]

    return [
        {**chunks[i], "similarity_score": float(scores[i])}
        for i in ranked
    ]


def run_demo(chunks, model, batch_size=32):
    """Encode the repository once, then display the top three source passages."""
    embeddings = generate_embeddings(chunks, model, batch_size)
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Matrix size: {embeddings.nbytes / 1024**2:.2f} MiB")
    print("All rows are finite and normalized.")

    question = "How does Requests add HTTP Basic authentication to a request?"
    print(f"\nQuestion: {question}")
    results = search_chunks(question, chunks, embeddings, model, k=3)
    for rank, result in enumerate(results, start=1):
        print(
            f"\n{rank}. {result['file_path']} "
            f"(lines {result['start_line']}-{result['end_line']}) "
            f"score={result['similarity_score']:.4f}"
        )
        print(result["content"][:300])

    return embeddings
