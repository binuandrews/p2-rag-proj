"""Show the search candidates, their reranker scores, and the chunks that are kept.

Run from the project root with the virtual environment's Python:
    .venv\\Scripts\\python.exe demo_reranker.py

It makes one embedding call, for the question. It does not call the chat model.
The first run loads the cross-encoder model, which takes a moment.
"""

import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*sunset.*")

from src.embeddings import get_embeddings
from src.hybrid_retriever import hybrid_retrieve
from src.rag_pipeline import prepare_index
from src.reranker import rerank_chunks

QUESTION = "What does policy code WELL-600 cover?"
CANDIDATE_COUNT = 8
KEEP_COUNT = 4


# Print each candidate in the order given, with its reranker score.
def show_candidates(title, candidates):
    print(title)
    for number, item in enumerate(candidates, start=1):
        chunk_id = item["document"].metadata["chunk_id"]
        print(f"  {number}. {chunk_id:<28} raw score {item['rerank_score']:>8.4f}")
    print()


# Print the kept chunks in their new order, with their reranker scores.
def show_kept(title, kept):
    print(title)
    for item in kept:
        chunk_id = item["document"].metadata["chunk_id"]
        print(f"  {item['rank']}. {chunk_id:<28} rerank score {item['rerank_score']:.4f}")
    print()


# Load the index, take the search candidates, rerank them, and print both lists.
def main():
    store, chunks, _warnings = prepare_index()
    vector = get_embeddings().embed_query(QUESTION)

    candidates = hybrid_retrieve(store, chunks, QUESTION, vector, k=CANDIDATE_COUNT)
    candidates = candidates[:CANDIDATE_COUNT]
    search_order = list(candidates)

    kept = rerank_chunks(QUESTION, candidates, top_k=KEEP_COUNT)

    show_candidates("Candidates, in search order:", search_order)
    show_kept("Kept after reranking:", kept)


if __name__ == "__main__":
    main()
