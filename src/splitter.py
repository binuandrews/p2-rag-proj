"""Split long handbook documents into overlapping chunks.

Large files mix several topics. Retrieval works better on a short passage
about one topic than on an entire policy document. Overlap keeps a sentence
that lands on a cut from being lost.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


# Split documents and keep the source metadata on every chunk.
#
# Example:
#     input:  one 1,500-character leave policy
#     output: several chunks near chunk_size, each still labeled sample.pdf
#
# Each chunk also gets a stable chunk_id such as "sample.pdf::chunk-2".
# Hybrid search uses that id to merge vector hits and keyword hits.
def split_documents(documents, chunk_size=None, chunk_overlap=None):
    size = config.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    if size <= 0:
        raise RuntimeError("Chunk size must be a positive number.")
    if overlap < 0 or overlap >= size:
        raise RuntimeError("Chunk overlap must be smaller than the chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
    )
    chunks = splitter.split_documents(documents)

    counts_by_source = {}
    prepared = []
    for chunk in chunks:
        text = (chunk.page_content or "").strip()
        if not text:
            continue
        source = chunk.metadata.get("source", "unknown")
        counts_by_source[source] = counts_by_source.get(source, 0) + 1
        chunk.metadata["chunk_id"] = f"{source}::chunk-{counts_by_source[source]}"
        chunk.page_content = text
        prepared.append(chunk)
    return prepared
# sample.pdf::chunk-1 , sample.pdf::chunk-2