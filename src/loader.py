"""Load handbook files from the data directory.

TXT, PDF, DOCX, and JSON FAQ files all become LangChain Documents
with the same kind of metadata: source filename and source type.
"""

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*langchain-community.*sunset.*")

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

import config

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".json"}


# Drop blank documents and normalize metadata to the filename.
def _keep_readable(documents, source_name, source_type):
    readable = []
    for document in documents:
        text = (document.page_content or "").strip()
        if not text:
            continue
        metadata = dict(document.metadata or {})
        metadata["source"] = source_name
        metadata["source_type"] = source_type
        if "page" in metadata and metadata["page"] is not None:
            metadata["page"] = int(metadata["page"]) + 1
        readable.append(Document(page_content=text, metadata=metadata))
    return readable


def _load_text(path):
    loader = TextLoader(str(path), encoding="utf-8")
    return _keep_readable(loader.load(), path.name, "txt")


def _load_pdf(path):
    loader = PyPDFLoader(str(path))
    return _keep_readable(loader.load(), path.name, "pdf")


def _load_docx(path):
    loader = Docx2txtLoader(str(path))
    return _keep_readable(loader.load(), path.name, "docx")


# Turn FAQ records into one document per question.
#
# Accepted shapes:
#     [{"id": "FAQ-001", "question": "...", "answer": "..."}]
#     {"faqs": [ ... the same objects ... ]}
def _load_faq_json(path):
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeError as error:
        raise RuntimeError(f"file is not valid UTF-8 ({error})") from error

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid JSON ({error})") from error

    if isinstance(payload, dict) and isinstance(payload.get("faqs"), list):
        records = payload["faqs"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise RuntimeError("JSON FAQ data must be a list, or an object with a faqs list.")

    documents = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            continue
        question = str(record.get("question", "")).strip()
        answer = str(record.get("answer", "")).strip()
        if not question and not answer:
            continue
        faq_id = str(record.get("id") or f"FAQ-{index:03d}").strip()
        text = f"{faq_id}\nQuestion: {question}\nAnswer: {answer}"
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "source_type": "faq",
                    "faq_id": faq_id,
                },
            )
        )
    return documents


# Dispatch one file to the loader for its extension.
def _load_one_file(path):
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _load_text(path)
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix == ".json":
        return _load_faq_json(path)
    return []


# Return the supported filenames in the data directory, sorted by name.
def list_source_files(data_dir=None):
    data_path = Path(data_dir or config.DATA_DIR)
    if not data_path.exists():
        return []
    names = []
    for path in sorted(data_path.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            names.append(path.name)
    return names


# Load every supported file.
#
# Returns (documents, warnings). Unreadable files are skipped and described
# in warnings so one bad file does not stop the whole demo.
#
# Example:
#     documents, warnings = load_documents()
#     documents[0].metadata["source"]  # "sample.txt"
def load_documents(data_dir=None):
    data_path = Path(data_dir or config.DATA_DIR)
    documents = []
    warnings = []

    if not data_path.exists():
        return [], [f"Data directory not found: {data_path}"]

    files = [path for path in sorted(data_path.iterdir()) if path.is_file()]
    if not files:
        return [], ["The data directory is empty. Add TXT, PDF, DOCX, or JSON files."]

    for path in files:
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            warnings.append(f"Skipped unsupported file: {path.name}")
            continue
        if path.stat().st_size == 0:
            warnings.append(f"Skipped empty file: {path.name}")
            continue
        try:
            loaded = _load_one_file(path)
        except Exception as error:
            warnings.append(f"Could not read {path.name}: {error}")
            continue
        if not loaded:
            warnings.append(f"No readable text found in {path.name}.")
            continue
        documents.extend(loaded)

    return documents, warnings