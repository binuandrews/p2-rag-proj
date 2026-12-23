"""Show the pairs that FAISS returns, and what retrieve_by_vector() builds from them.

Run from the project root with the virtual environment's Python:
    .venv\\Scripts\\python.exe demo_retriever.py

It makes one embedding call, for the question. It does not call the chat model.
"""

import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*sunset.*")

from src.embeddings import get_embeddings
from src.rag_pipeline import prepare_index
from src.retriever import retrieve_by_vector

QUESTION = "How many days a week can I work from home after probation?"
K = 4


# Embed the question, ask FAISS for the nearest chunks, and print the pairs.
def show_pairs(store, vector):
    pairs = store.similarity_search_with_score_by_vector(vector, k=K)
    print(type(pairs).__name__, type(pairs[0]).__name__, len(pairs[0]))
    print("\n".join(f"{doc.metadata['chunk_id']} {float(distance):.4f}" for doc, distance in pairs))


# Print the fields that retrieve_by_vector() builds for each result.
def show_results(store, vector):
    results = retrieve_by_vector(store, vector, k=K)
    print([
        (r["rank"], round(r["vector_distance"], 4), r["bm25_score"], r["rrf_score"], r["rerank_score"])
        for r in results
    ])


# Load the saved index, embed the question once, and show both views.
def main():
    store, _chunks, _warnings = prepare_index()
    vector = get_embeddings().embed_query(QUESTION)
    show_pairs(store, vector)
    show_results(store, vector)


if __name__ == "__main__":
    main()
