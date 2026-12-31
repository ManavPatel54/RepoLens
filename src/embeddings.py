
def count_tokens(text, tokenizer):
    encoded = tokenizer(
        text,
        truncation=False,
        add_special_tokens=True
    )

    return len(encoded["input_ids"])

def analyze_chunk_tokens(chunks, tokenizer, max_tokens):

    token_counts = []

    oversized_chunks = []

    for chunk in chunks:
        token_count = count_tokens(chunk["content"], tokenizer)

        token_counts.append(token_count)

        if token_count > max_tokens :

            oversized_chunks.append({
                "chunk_id" : chunk["chunk_id"],
                "token_count" : token_count
            })

    stats = {
        "total_chunks": len(token_counts),
        "total_tokens": sum(token_counts),
        "min_tokens": min(token_counts, default=0),
        "max_tokens": max(token_counts, default=0),
        "avg_tokens": sum(token_counts) / len(token_counts) if token_counts else 0,
        "oversized_count": len(oversized_chunks),
        "oversized_chunks": oversized_chunks,
        "oversized_percentage": (
            len(oversized_chunks) / len(token_counts) * 100
            if token_counts else 0
        ),
    }

    return stats
