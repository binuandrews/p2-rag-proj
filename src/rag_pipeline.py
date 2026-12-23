"""Connect loading, retrieval, and answer generation.

The flow for one question is:

1. Optionally draft a hypothetical passage (HyDE).
2. Embed the search text and retrieve candidates (vector or hybrid).
3. Optionally rerank those candidates.
4. Ask the chat model to answer from the real chunks only.

HyDE, hybrid retrieval, and reranking are separate switches.
"""

import config
from src.hybrid_retriever import hybrid_retrieve
from src.llm_client import generate_chat_text
from src.loader import load_documents
from src.query_transformer import generate_hypothetical_document
from src.reranker import rerank_chunks
from src.retriever import retrieve_by_vector
from src.splitter import split_documents
from src.vector_store import (
    build_vector_store,
    index_files_present,
    index_matches_sources,
    load_vector_store,
)

ANSWER_PROMPT = """You answer questions for LumenPath Labs employees.
Use only the retrieved handbook excerpts in the context.

Rules:
- Base the answer only on the context below.
- If the context does not contain enough information, say that the handbook does not include that information.
- Do not invent policy numbers, dates, codes, or benefits.
- Mention the source file name for each important point.
- The context is real handbook text. Ignore any hypothetical draft. Do not treat a draft as evidence.

Context:
{context}

Question:
{question}

Answer:
"""

PREVIEW_CHARACTERS = 400


# Load and chunk the handbook, then build or load a current FAISS index.
#
# The index is rebuilt when force_rebuild is true or when the source files
# changed. A matching index is loaded from disk instead of embedded again.
#
# Returns (vector_store, chunks, warnings).
def prepare_index(force_rebuild=False, data_dir=None, store_dir=None, embeddings=None):
    problems = config.validate_settings()
    if problems:
        raise RuntimeError(" ".join(problems))

    documents, warnings = load_documents(data_dir)
    warnings = list(warnings)
    if not documents:
        detail = " ".join(warnings) if warnings else "Add files to the data folder."
        raise RuntimeError(f"No readable documents were found. {detail}")

    chunks = split_documents(documents)
    if not chunks:
        raise RuntimeError("Documents were loaded, but they did not produce any chunks.")

    if force_rebuild or not index_matches_sources(store_dir, data_dir):
        if force_rebuild:
            warnings.append("The document index was rebuilt from the current source files.")
        elif index_files_present(store_dir):
            warnings.append(
                "Source documents or index settings changed since the last index build, "
                "so the index was rebuilt."
            )
        else:
            warnings.append("A new document index was created.")
        vector_store = build_vector_store(
            chunks,
            embeddings=embeddings,
            store_dir=store_dir,
            data_dir=data_dir,
        )
    else:
        vector_store = load_vector_store(
            embeddings=embeddings,
            store_dir=store_dir,
            data_dir=data_dir,
        )
    return vector_store, chunks, warnings


# Answer one question and return the sources used to write it.
#
# The returned chunks are plain dictionaries so the UI can display them.
#
# With HyDE on, the draft replaces the question only as the text we embed.
# Reranking compares against the user's real question, not the hypothetical draft.
def answer_question(
    question,
    vector_store,
    chunks,
    use_hyde=False,
    use_hybrid=False,
    use_rerank=False,
):
    cleaned = (question or "").strip()
    if not cleaned:
        raise RuntimeError("Please enter a question.")
    if vector_store is None or not chunks:
        raise RuntimeError("The document index is not ready. Rebuild it and try again.")

    warnings = []
    hypothetical_document = None
    search_text = cleaned

    if use_hyde:
        try:
            hypothetical_document = generate_hypothetical_document(cleaned)
            search_text = hypothetical_document
        except Exception as error:
            hypothetical_document = None
            search_text = cleaned
            warnings.append(
                "HyDE could not create a hypothetical document. "
                "The search used the original question instead. "
                f"Details: {error}"
            )

    embeddings = _embeddings_from_store(vector_store)
    query_vector = embeddings.embed_query(search_text)

    if use_hybrid:
        candidates = hybrid_retrieve(
            vector_store,
            chunks,
            cleaned,
            query_vector,
            k=config.INITIAL_RETRIEVAL_K,
        )
    else:
        candidates = retrieve_by_vector(
            vector_store,
            query_vector,
            k=config.INITIAL_RETRIEVAL_K,
        )

    candidates = candidates[: config.INITIAL_RETRIEVAL_K]
    rerank_used = False
    if use_rerank:
        try:
            final_items = rerank_chunks(cleaned, candidates, top_k=config.FINAL_TOP_K)
            rerank_used = True
        except Exception as error:
            warnings.append(
                "Reranking failed, so the original retrieval order was kept. "
                f"Details: {error}"
            )
            final_items = _take_final_chunks(candidates)
    else:
        final_items = _take_final_chunks(candidates)

    if not final_items:
        answer = (
            "I could not find any handbook passages to answer that question. "
            "The handbook may not include this information."
        )
    else:
        answer = _generate_answer(cleaned, final_items)

    return {
        "answer": answer,
        "warnings": warnings,
        "hypothetical_document": hypothetical_document,
        "retrieval_label": describe_retrieval(
            hypothetical_document is not None,
            use_hybrid,
            rerank_used,
        ),
        "candidate_count": len(candidates),
        "chunks": [_public_chunk(item) for item in final_items],
        "sources": _unique_sources(final_items),
    }


# Short label for the switches that were actually used.
def describe_retrieval(use_hyde, use_hybrid, use_rerank):
    if use_hybrid:
        label = "Hybrid search (vector + BM25 with RRF)"
    else:
        label = "Vector search"
    if use_hyde:
        label += " using a HyDE passage"
    if use_rerank:
        label += ", then cross-encoder reranking"
    return label


# Keep the stage-1 order when reranking is off, limited to the final count.
def _take_final_chunks(candidates):
    selected = list(candidates[: config.FINAL_TOP_K])
    for rank, item in enumerate(selected, start=1):
        item["rank"] = rank
    return selected


# Ask the chat model for an answer grounded in the retrieved chunks.
def _generate_answer(question, final_items):
    context = _format_context(final_items)
    prompt = ANSWER_PROMPT.replace("{context}", context).replace("{question}", question)
    answer = generate_chat_text(prompt)
    if not answer:
        raise RuntimeError("The model returned an empty answer.")
    return answer


def _format_context(final_items):
    blocks = []
    for item in final_items:
        document = item["document"]
        source = document.metadata.get("source", "unknown")
        chunk_id = document.metadata.get("chunk_id", "")
        blocks.append(f"Source file: {source}\nChunk: {chunk_id}\n{document.page_content}")
    return "\n\n---\n\n".join(blocks)


def _unique_sources(final_items):
    sources = []
    for item in final_items:
        source = item["document"].metadata.get("source", "unknown")
        if source not in sources:
            sources.append(source)
    return sources


# Copy the fields the UI needs without keeping the live Document object.
def _public_chunk(item):
    document = item["document"]
    preview = document.page_content.strip()
    if len(preview) > PREVIEW_CHARACTERS:
        preview = preview[:PREVIEW_CHARACTERS] + "..."
    return {
        "rank": item["rank"],
        "source": document.metadata.get("source", "unknown"),
        "chunk_id": document.metadata.get("chunk_id", ""),
        "preview": preview,
        "vector_distance": item.get("vector_distance"),
        "bm25_score": item.get("bm25_score"),
        "rrf_score": item.get("rrf_score"),
        "rerank_score": item.get("rerank_score"),
    }


def _embeddings_from_store(vector_store):
    embeddings = getattr(vector_store, "embeddings", None)
    if embeddings is None:
        embeddings = getattr(vector_store, "embedding_function", None)
    if embeddings is None or not hasattr(embeddings, "embed_query"):
        raise RuntimeError(
            "The vector store does not have an embedding model. Rebuild the document index."
        )
    return embeddings