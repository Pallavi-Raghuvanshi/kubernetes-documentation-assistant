# src/retrieval/hybrid_retrieval.py

def hybrid_search(
    bm25_results: list[dict],
    chunk_tokens: list[list[str]],
    bm25_query_tokens: list[str],
    dense_results: list[dict],
    top_k: int = 10,
    rrf_k: int = 60,
) -> tuple[list[dict], list[str]]:

    # Reciprocal Rank Fusion: combine rankings, not raw scores.
    fused = {}

    for results in (bm25_results, dense_results):
        for result in results:
            chunk_id = result["chunk_id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "source": result["source"],
                    "score": 0.0,
                    "text": result["text"],
                    "chunk_tokens": chunk_tokens[result["chunk_id"]],
                }

            fused[chunk_id]["score"] += (1.0 / (rrf_k + result["rank"]))

    ranked_results = sorted(
        fused.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]

    for rank, result in enumerate(ranked_results, start=1):
        result["rank"] = rank

    return ranked_results, bm25_query_tokens