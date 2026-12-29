def precision_at_k(retrieved_ids, relevant_ids, k):
    results = retrieved_ids[:k]

    if not results:
        return 0.0

    relevant = sum(
        chunk_id in relevant_ids
        for chunk_id in results
    )

    return relevant / len(results)


def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0

    relevant = sum(
        chunk_id in relevant_ids
        for chunk_id in retrieved_ids[:k]
    )

    return relevant / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0