"""OpenAI or Gemini embeddings for documents and questions.

FAISS calls embed_documents while the index is built, and embed_query
when a question is searched.
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

import config


# Build the embedding model for the provider chosen in config.json.
def get_embeddings():
    if not config.api_key_is_configured():
        raise RuntimeError(config.missing_api_key_message())

    if config.provider_name() == "openai":
        return OpenAIEmbeddings(
            model=config.embedding_model_name(),
            api_key=config.get_api_key(),
            timeout=60,
        )
    return GoogleGenerativeAIEmbeddings(
        model=config.embedding_model_name(),
        google_api_key=config.get_api_key(),
    )