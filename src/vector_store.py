"""Build, save, and load a local FAISS index.

The index is trusted only when manifest.json says this app wrote it and the
source fingerprint saved there still matches the files in data/ and the index
settings. A changed handbook file, provider, embedding model, or chunk setting
is never searched through an old index.
"""

import hashlib
import json
import warnings
from pathlib import Path

# langchain-community is in maintenance mode, but it is still the simple
# LangChain API for a local FAISS index. Hide the sunset warning in class.
warnings.filterwarnings("ignore", message=".*langchain-community.*sunset.*")

from langchain_community.vectorstores import FAISS

import config
from src.embeddings import get_embeddings
from src.loader import SUPPORTED_EXTENSIONS

# Written into manifest.json, so we only trust an index this app created.
APP_MARKER = "advanced-rag"


# Hash the source files and the settings that change the index.
#
# Example:
#     edit data/sample.txt          ->  the fingerprint changes
#     switch llm_provider to openai ->  the fingerprint changes
#     rebuild                       ->  the new fingerprint is saved with the index
#
# Gemini and OpenAI vectors have different lengths, and chunk settings change
# which texts are stored, so any of these edits makes the saved index stale.
def source_fingerprint(data_dir=None):
    data_path = Path(data_dir or config.DATA_DIR)
    digest = hashlib.sha256()
    settings = [
        config.provider_name(),
        config.embedding_model_name(),
        str(config.CHUNK_SIZE),
        str(config.CHUNK_OVERLAP),
    ]
    digest.update("\n".join(settings).encode("utf-8"))
    digest.update(b"\0")
    if data_path.exists():
        for path in sorted(data_path.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def _manifest_path(store_dir):
    return Path(store_dir) / config.MANIFEST_FILENAME


# True when the local FAISS files and manifest.json exist.
def index_files_present(store_dir=None):
    folder = Path(store_dir or config.VECTOR_STORE_DIR)
    return (
        (folder / "index.faiss").is_file()
        and (folder / "index.pkl").is_file()
        and _manifest_path(folder).is_file()
    )


# Read manifest.json from beside the index.
#
# Returns None when the file is missing, cannot be parsed, or was not written
# by this app. index.pkl is a pickle file, so an index without a manifest from
# this app is never trusted.
def read_manifest(store_dir=None):
    path = _manifest_path(store_dir or config.VECTOR_STORE_DIR)
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(manifest, dict) or manifest.get("created_by") != APP_MARKER:
        return None
    return manifest


# Read the fingerprint from the manifest, or None.
def saved_fingerprint(store_dir=None):
    manifest = read_manifest(store_dir)
    return manifest.get("fingerprint") if manifest else None


# True when a saved index was built from the current source files.
def index_matches_sources(store_dir=None, data_dir=None):
    if not index_files_present(store_dir):
        return False
    return saved_fingerprint(store_dir) == source_fingerprint(data_dir)


# Create a FAISS index from chunks and write it, with manifest.json, under
# vector_store/.
#
# embeddings can be passed by tests. The app leaves it empty and uses the
# provider chosen in config.json.
def build_vector_store(chunks, embeddings=None, store_dir=None, data_dir=None):
    if not chunks:
        raise RuntimeError("Cannot build an index because there are no chunks.")

    folder = Path(store_dir or config.VECTOR_STORE_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    embedding_model = embeddings if embeddings is not None else get_embeddings()

    vector_store = FAISS.from_documents(chunks, embedding_model)
    vector_store.save_local(str(folder))

    manifest = {
        "created_by": APP_MARKER,
        "fingerprint": source_fingerprint(data_dir),
        "provider": config.provider_name(),
        "embedding_model": config.embedding_model_name(),
    }
    _manifest_path(folder).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return vector_store


# Load the local index only when it matches the current source files.
#
# allow_dangerous_deserialization is limited to this folder. The index is a
# pickle file, so we load it only after checking that this app created it
# for the current handbook files.
def load_vector_store(embeddings=None, store_dir=None, data_dir=None):
    folder = Path(store_dir or config.VECTOR_STORE_DIR)
    if not index_files_present(folder):
        raise RuntimeError(
            "No saved FAISS index was found. Rebuild the document index before asking questions."
        )
    if saved_fingerprint(folder) != source_fingerprint(data_dir):
        raise RuntimeError(
            "The saved FAISS index does not match the files in the data folder. "
            "Rebuild the index. This app will not search a stale index."
        )

    embedding_model = embeddings if embeddings is not None else get_embeddings()
    return FAISS.load_local(
        str(folder),
        embedding_model,
        allow_dangerous_deserialization=True,
    )