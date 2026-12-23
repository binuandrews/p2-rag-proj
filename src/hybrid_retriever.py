"""Hybrid retrieval: FAISS vectors plus BM25 keywords, fused with RRF.

Vector search is good when the question uses different words than the handbook.
BM25 is good when the exact token matters, such as a policy code like PTO-15.
Reciprocal Rank Fusion combines the two ranked lists without pretending that
a vector distance and a BM25 score are the same kind of number.
"""

import re

from rank_bm25 import BM25Okapi

import config
from src.retriever import retrieve_by_vector


# Lowercase word tokenizer. Example: "Policy PTO-15" -> ["policy", "pto", "15"].
def tokenize(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


# Return the top keyword matches for the original user question.
#
# Scores of zero are dropped. They mean the question and the chunk share no tokens,
# so they should not receive a rank bonus.
def search_bm25(chunks, query, k):
    if not chunks:
        return []

    tokenized_chunks = [tokenize(chunk.page_content) for chunk in chunks]
    if not any(tokenized_chunks):
        return []

    bm25 = BM25Okapi(tokenized_chunks)
    scores = bm25.get_scores(tokenize(query))   # SCORES = [2.75 , 1.5 , ... ]
    ranked_indexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    # 0 , 1 , 2 , 3 , 4 , 5 
    # 1.2 , 3.2 , 4.5 ==> 3 , 2 , 1

    results = []
    for index in ranked_indexes:
        score = float(scores[index])
        if score <= 0:
            continue
        results.append(
            {
                "document": chunks[index],
                "rank": len(results) + 1,
                "vector_distance": None,
                "bm25_score": score,
                "rrf_score": None,
                "rerank_score": None,
            }
        )
        if len(results) >= k:
            break
    return results


# Combine ranked lists with Reciprocal Rank Fusion.
#
# RRF does not compare raw scores. A chunk earns points from each list based
# on its rank:
#
#     contribution = 1 / (rrf_k + rank)
#
# Rank 1 with rrf_k 60 contributes 1/61. A chunk near the top of either list
# rises in the fused list. The same chunk found by both methods is kept once
# and receives both contributions.
#
# Example:
#     vector ranks:  [chunk A, chunk B]  A = 1/(60+1) + 0 , B = 1/62 + 1/61 , C = 0 + 1/62 = 1/62 
#     keyword ranks: [chunk B, chunk C]
#     fused order:   B (in both), then A and C
#
# The chunk_id is the key that merges a chunk found by both searches into one entry.
def reciprocal_rank_fusion(result_lists, rrf_k=None):
    constant = config.RRF_K if rrf_k is None else rrf_k

    fused = {}
    for results in result_lists: # [ [L1 ] ]
        for item in results: # [ L1]
            document = item["document"]
            key = document.metadata["chunk_id"]
            if key not in fused:
                fused[key] = {
                    "document": document,
                    "rank": 0,
                    "vector_distance": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                    "rerank_score": None,
                }
            fused[key]["rrf_score"] += 1.0 / (constant + item["rank"])
            if item.get("vector_distance") is not None:
                fused[key]["vector_distance"] = item["vector_distance"]
            if item.get("bm25_score") is not None:
                fused[key]["bm25_score"] = item["bm25_score"]

    ordered = sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)
    for rank, item in enumerate(ordered, start=1):
        item["rank"] = rank
    return ordered


# Retrieve with FAISS and BM25, then fuse the rankings.
#
# query_vector is the embedding of the search text. With HyDE enabled, that
# text is the hypothetical passage. BM25 still uses the original question so
# a policy code typed by the user is not replaced by the draft.
def hybrid_retrieve(vector_store, chunks, question, query_vector, k=None):
    result_count = config.INITIAL_RETRIEVAL_K if k is None else k
    vector_results = retrieve_by_vector(vector_store, query_vector, k=result_count)
    keyword_results = search_bm25(chunks, question, k=result_count)
    return reciprocal_rank_fusion([vector_results, keyword_results])
