"""Show the vector list, the BM25 list, and the fused hybrid list for one question.

Run from the project root with the virtual environment's Python:
    .venv\\Scripts\\python.exe demo_hybrid.py

It makes one embedding call, for the question. It does not call the chat model.
"""

import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*sunset.*")

from src.embeddings import get_embeddings
from src.hybrid_retriever import hybrid_retrieve, search_bm25
from src.rag_pipeline import prepare_index
from src.retriever import retrieve_by_vector

QUESTION = "What does policy code WELL-600 cover?"
K = 8


# Print the chunk ids in the order a list gives them, with one number per row.
def show_list(title, results, number_key):
    print(title)
    for item in results:
        number = item[number_key]
        text = "-" if number is None else f"{number:.4f}"
        print(f"  {item['rank']}. {item['document'].metadata['chunk_id']:<28} {text}")
    print()


# Load the index, run the three searches, and print each list.
def main():
    store, chunks, _warnings = prepare_index()
    vector = get_embeddings().embed_query(QUESTION)

    show_list("Vector list (distance, lower is closer):",
              retrieve_by_vector(store, vector, k=K), "vector_distance")
    show_list("BM25 list (keyword score, higher is better):",
              search_bm25(chunks, QUESTION, k=K), "bm25_score")
    show_list("Fused hybrid list (RRF score, higher is better):",
              hybrid_retrieve(store, chunks, QUESTION, vector, k=K), "rrf_score")


if __name__ == "__main__":
    main()
