"""Baseline semantic retrieval with FAISS.

This is ordinary vector search: embed the query, find the nearest chunks.
Advanced techniques in the other modules are compared against this baseline.
Vector distance is an L2 distance. A smaller distance means a closer chunk.
It is not a reranker score and should not be compared with one.
"""

import config


# Return the nearest chunks for a vector that is already embedded.
#
# Example:
#     query vector for "parental leave"
#     -> sample.pdf chunks, each with a vector distance
def retrieve_by_vector(vector_store, query_vector, k=None):
    result_count = config.INITIAL_RETRIEVAL_K if k is None else k
    pairs = vector_store.similarity_search_with_score_by_vector(
        query_vector,
        k=result_count,
    )

    results = []
    for rank, (document, distance) in enumerate(pairs, start=1):
        results.append(
            {
                "document": document,
                "rank": rank,
                "vector_distance": float(distance),
                "bm25_score": None,
                "rrf_score": None,
                "rerank_score": None,
            }
        )
    return results
