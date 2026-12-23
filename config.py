import json
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_FILE = PROJECT_ROOT / "config.json"
load_dotenv(PROJECT_ROOT / ".env")

# Every setting config.json may contain, grouped by the type its value must have.
TEXT_SETTINGS = (
    "llm_provider",
    "openai_chat_model",
    "openai_embedding_model",
    "gemini_chat_model",
    "gemini_embedding_model",
    "reranker_model",
)
WHOLE_NUMBER_SETTINGS = (
    "chunk_size",
    "chunk_overlap",
    "initial_retrieval_k",
    "final_top_k",
    "rrf_k",
)
SWITCH_SETTINGS = ("enable_hyde", "enable_hybrid", "enable_reranking")


# Read config.json and check that every value has the right type.
#
# bool is a kind of int in Python, so true/false would pass a whole-number
# check. That is why the number check rejects bool values first.
def load_settings(path=CONFIG_FILE):

    if not path.exists():
        raise RuntimeError(
            f"Settings file not found: {path}. Create config.json in the project folder."
        )

    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"config.json is not valid JSON (line {error.lineno}, column {error.colno}). "
            "Check for a missing comma or quote."
        ) from error

    if not isinstance(settings, dict):
        raise RuntimeError("config.json must contain one JSON object inside { }.")

    allowed = TEXT_SETTINGS + WHOLE_NUMBER_SETTINGS + SWITCH_SETTINGS
    for name in settings:
        if name not in allowed:
            raise RuntimeError(
                f"Unknown setting '{name}' in config.json. "
                f"Allowed settings: {', '.join(allowed)}."
            )
    for name in allowed:
        if name not in settings:
            raise RuntimeError(f"config.json is missing the setting '{name}'.")

    for name in TEXT_SETTINGS:
        if not isinstance(settings[name], str) or not settings[name].strip():
            raise RuntimeError(f"'{name}' in config.json must be a non-empty text value in quotes.")

    for name in WHOLE_NUMBER_SETTINGS:
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise RuntimeError(f"'{name}' in config.json must be a whole number without quotes.")
    for name in SWITCH_SETTINGS:
        if not isinstance(settings[name], bool):
            raise RuntimeError(f"'{name}' in config.json must be true or false, without quotes.")

    return settings


_settings = load_settings()


LLM_PROVIDER = _settings["llm_provider"]


OPENAI_CHAT_MODEL = _settings["openai_chat_model"]
OPENAI_EMBEDDING_MODEL = _settings["openai_embedding_model"]
GEMINI_CHAT_MODEL = _settings["gemini_chat_model"]
GEMINI_EMBEDDING_MODEL = _settings["gemini_embedding_model"]


RERANKER_MODEL = _settings["reranker_model"]

CHUNK_SIZE = _settings["chunk_size"]
CHUNK_OVERLAP = _settings["chunk_overlap"]

INITIAL_RETRIEVAL_K = _settings["initial_retrieval_k"]
FINAL_TOP_K = _settings["final_top_k"]

ENABLE_HYDE = _settings["enable_hyde"]
ENABLE_HYBRID = _settings["enable_hybrid"]
ENABLE_RERANKING = _settings["enable_reranking"]

# Reciprocal Rank Fusion constant. 60 is the usual default from the RRF paper.
RRF_K = _settings["rrf_k"]

VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
DATA_DIR = PROJECT_ROOT / "data"
MANIFEST_FILENAME = "manifest.json"

SUPPORTED_PROVIDERS = ("openai", "gemini")
API_KEY_NAMES = {"openai": "OPENAI_API_KEY", "gemini": "GOOGLE_API_KEY"}


# Return llm_provider from config.json in lowercase, such as "gemini".
def provider_name():
    return LLM_PROVIDER.strip().lower()


# Human-readable provider name for messages, such as "Gemini".
def provider_label():
    return "OpenAI" if provider_name() == "openai" else "Gemini"


# Return the chat model that matches the selected provider.
def chat_model_name():
    if provider_name() == "openai":
        return OPENAI_CHAT_MODEL
    return GEMINI_CHAT_MODEL


# Return the embedding model that matches the selected provider.
def embedding_model_name():
    if provider_name() == "openai":
        return OPENAI_EMBEDDING_MODEL
    return GEMINI_EMBEDDING_MODEL


# Return a list of human-readable problems in the config.json values.
def validate_settings():
    problems = []
    if provider_name() not in SUPPORTED_PROVIDERS:
        problems.append(
            f"Unsupported llm_provider '{LLM_PROVIDER}' in config.json. Use 'openai' or 'gemini'."
        )
    if not OPENAI_CHAT_MODEL or not OPENAI_EMBEDDING_MODEL:
        problems.append("Set openai_chat_model and openai_embedding_model in config.json.")
    if not GEMINI_CHAT_MODEL or not GEMINI_EMBEDDING_MODEL:
        problems.append("Set gemini_chat_model and gemini_embedding_model in config.json.")
    if not RERANKER_MODEL:
        problems.append("Set reranker_model in config.json.")
    if CHUNK_SIZE <= 0:
        problems.append("chunk_size in config.json must be a positive number.")
    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        problems.append("chunk_overlap in config.json must be zero or more, and smaller than chunk_size.")
    if INITIAL_RETRIEVAL_K <= 0 or FINAL_TOP_K <= 0:
        problems.append("initial_retrieval_k and final_top_k in config.json must be positive.")
    if FINAL_TOP_K > INITIAL_RETRIEVAL_K:
        problems.append("final_top_k cannot be larger than initial_retrieval_k in config.json.")
    if RRF_K < 1:
        problems.append("rrf_k in config.json must be at least 1.")
    return problems


# Name of the .env variable for the selected provider, such as GOOGLE_API_KEY.
def api_key_name():
    return API_KEY_NAMES.get(provider_name(), "OPENAI_API_KEY")


# Return the selected provider's API key, or an empty string when it is not set.
def get_api_key():
    return os.getenv(api_key_name(), "").strip()


# True when an API key for the selected provider is in the environment or .env.
def api_key_is_configured():
    return bool(get_api_key())


# Explain how to fix a missing API key for the selected provider.
def missing_api_key_message():
    return (
        f"{api_key_name()} is missing. Copy .env.example to .env, paste your "
        f"{provider_label()} API key, save the file, and restart the Streamlit app."
    )