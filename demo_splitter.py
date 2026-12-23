import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.loader import load_documents
from src.splitter import split_documents

documents, _ = load_documents()
chunks = split_documents(documents)

print("documents:", len(documents), "chunks:", len(chunks))
print()

for chunk in chunks:
    metadata = chunk.metadata
    preview = " ".join(chunk.page_content.split())[:40]
    print(
        metadata["chunk_id"],
        len(chunk.page_content), "characters",
        "page", metadata.get("page", "-"),
        repr(preview),
    )

print()
for chunk in chunks:
    if chunk.metadata["chunk_id"] == "sample.txt::chunk-5":
        print(chunk.metadata)
        print(chunk.page_content)

print()
for overlap in [80, 0]:
    for chunk in split_documents(documents, 650, overlap):
        is_workplace_guide = chunk.metadata["source"] == "sample.txt"
        if is_workplace_guide and "when a child or adult dependent is ill" in chunk.page_content:
            print("overlap", overlap, "->", chunk.metadata["chunk_id"], repr(chunk.page_content[:45]))

print()
for size, overlap in [(0, 0), (100, 100)]:
    try:
        split_documents(documents, size, overlap)
    except RuntimeError as error:
        print(size, overlap, "->", error)
