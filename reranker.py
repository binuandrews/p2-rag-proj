"""Second-stage retrieval with a cross-encoder reranker.

Vector search compares a question vector with chunk vectors. That is fast,
but two chunks can sit near the question for a loose reason. A cross-encoder
reads the question and one chunk together and scores that pair. The score is
a reranker relevance score. Higher means more relevant to the question.

This is slower than vector search, so it only looks at the short candidate
list from stage 1. Reranker scores are not vector distances and are not
BM25 scores. Do not compare those numbers directly.

Model download:
    The default model is cross-encoder/ms-marco-MiniLM-L-6-v2.
    The first run downloads it from Hugging Face into the local model cache.
    Install the packages in requirements.txt first. No extra API key is required.
    Change reranker_model in config.json to try another cross-encoder.
"""

import config

_cross_encoder = None


# Load the reranker once and reuse it for later questions.
#
# The sentence_transformers import sits inside the function so the app
# starts fast when reranking is off.
def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(config.RERANKER_MODEL)
    return _cross_encoder


# Score each question-and-chunk pair. Higher means more relevant.
def score_pairs(question, texts):
    model = get_cross_encoder()
    pairs = []
    for text in texts:
        pairs.append((question, text))
    raw_scores = model.predict(pairs, show_progress_bar=False)
    scores = []
    for score in raw_scores:
        scores.append(float(score))
    return scores


# Reorder stage-1 candidates and keep the top ones.
#
# Example:
#     candidates: 8 chunks in vector-search order
#     output: the 4 chunks the cross-encoder scored as most relevant
#
# An empty candidate list returns an empty list.
def rerank_chunks(question, candidates, top_k=None):
    if not candidates:
        return []

    keep = config.FINAL_TOP_K if top_k is None else top_k

    texts = []
    for item in candidates:
        texts.append(item["document"].page_content)
    scores = score_pairs(question, texts)

    for item, score in zip(candidates, scores):
        item["rerank_score"] = score

    ordered = sorted(candidates, key=lambda item: item["rerank_score"], reverse=True)
    selected = ordered[:keep]
    for rank, item in enumerate(selected, start=1):
        item["rank"] = rank
    return selected
