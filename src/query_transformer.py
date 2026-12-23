"""Hypothetical Document Embeddings (HyDE).

HyDE asks the chat model to draft a short passage that might answer the
question. That draft is embedded and used only to find real handbook chunks.

The draft is a retrieval aid. It is not evidence, and the final answer
must not quote it as a source. If drafting fails, the caller should search
with the original question instead.
"""

from src.llm_client import generate_chat_text

HYDE_PROMPT = """Write a short passage that could appear in an employee handbook and that answers the question.

Write it as handbook policy text. Use one paragraph of about 80 to 140 words.
Do not say that the passage is hypothetical, and do not say that you lack information.

Question:
{question} 
"""
# prompt what is wokf from home policy ?

# Fill the HyDE prompt. The question is inserted without str.format braces issues.
def build_hyde_prompt(question):
    return HYDE_PROMPT.replace("{question}", question.strip())


# Return a hypothetical handbook passage for the question.
#
# Example:
#     question: "Can I work from home if my child is sick?"
#     output: a short paragraph that sounds like a dependent-care policy
#
# The caller embeds this text and retrieves real chunks. The text itself
# is never added to the answer context.
def generate_hypothetical_document(question):
    passage = generate_chat_text(build_hyde_prompt(question))
    if not passage:
        raise RuntimeError("The model returned an empty hypothetical document.")
    return passage