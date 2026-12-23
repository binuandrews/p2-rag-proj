import sys
from pathlib import Path

import warnings
warnings.filterwarnings("ignore", message=".*langchain-community.*sunset.*")


sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.loader import load_documents

documents, warnings = load_documents()

print("documents:", len(documents))
print("warnings:", warnings)
print()

for index, document in enumerate(documents):
    metadata = document.metadata
    preview = " ".join(document.page_content.split())[:40]
    print(
        index,
        metadata["source"],
        metadata["source_type"],
        "page", metadata.get("page", "-"),
        "faq_id", metadata.get("faq_id", "-"),
        len(document.page_content), "characters",
        repr(preview),
    )

print()
shown = set()
for document in documents:
    kind = document.metadata["source_type"]
    if kind in shown:
        continue
    shown.add(kind)
    print(kind, document.metadata)

print()
print(repr(documents[0].page_content))
