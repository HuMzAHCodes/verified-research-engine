"""The one schema retry's message: why a structured reply failed, and the previous answer.

CONCEPT: claim-verification, decision 5 (D-74). Moved here from graph/llm.py,
unchanged, so the gateway and citation-checker-mcp repair a reply that does
not fit its schema the same way (rule G-8).
"""

from typing import Any

from pydantic import BaseModel


def describe_schema_failure(reply: dict[str, Any]) -> str:
    """Why a structured reply has no parsed value, in one line."""
    parsing_error = reply.get("parsing_error")
    if parsing_error is not None:
        return str(parsing_error)
    # CONCEPT: chat-provider-setting, decision 2. Vendors answer a structured
    # request differently (Gemini with JSON text, Groq and Mistral with a tool
    # call), so the message names neither.
    return "the reply held no structured answer to read"


def repair_instruction(schema: type[BaseModel], reply: dict[str, Any]) -> str:
    """The extra message sent with the one schema retry."""
    raw_message = reply.get("raw")
    previous_answer = ""
    if raw_message is not None:
        tool_calls = getattr(raw_message, "tool_calls", None) or []
        # .text, not .content: Gemini 3 answers in content blocks, each with
        # a "thought signature" that means nothing to the model reading it.
        previous_answer = str(tool_calls[0]["args"]) if tool_calls else raw_message.text
    return (
        f"Your previous answer did not fit the required {schema.__name__} format.\n"
        f"Problem: {describe_schema_failure(reply)}\n"
        f"Previous answer: {previous_answer[:1000]}\n"
        f"Answer the original request again in the {schema.__name__} format, "
        "with every required field filled in and only the allowed values."
    )
