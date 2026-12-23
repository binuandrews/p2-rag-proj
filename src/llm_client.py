"""Chat client for OpenAI or Gemini.

HyDE and the final answer both call generate_chat_text(). Retries for rate
limits and busy servers are handled by the OpenAI and Google client libraries
themselves, so this file does not add its own.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

import config


# Read plain text from a LangChain chat response.
def message_text(message):
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


# Return the chat model for the provider chosen in config.json.
def get_chat_model():
    if not config.api_key_is_configured():
        raise RuntimeError(config.missing_api_key_message())

    if config.provider_name() == "openai":
        return ChatOpenAI(
            model=config.chat_model_name(),
            api_key=config.get_api_key(),
            temperature=0,
            timeout=60,
        )

    return ChatGoogleGenerativeAI(
        model=config.chat_model_name(),
        google_api_key=config.get_api_key(),
        temperature=0,
        timeout=60,
    )


# Send one prompt to the chat model and return the text.
#
# Used for hypothetical documents and for the final answer.
def generate_chat_text(prompt):
    response = get_chat_model().invoke(prompt)
    return message_text(response).strip()