"""citation-checker-mcp: does this passage support this claim? One MCP tool.

CONCEPT: claim-verification (D-70 to D-75). The server's main file: it
defines the tool and wires the parts together. The check itself is in
checking.py, the prompt in prompt.py, the settings in config.py.

- Tool check_claim(claim, source_text): one claim and the passage it cites;
  returns a ClaimCheck (verdict, quote, reason) after the quote check. One
  model call per invocation, two if the reply needs its schema retry.

The server is stateless and knows nothing about jobs, findings, or drafts,
so any MCP host can use it unchanged (API_REFERENCE.md).

create_server() takes the checker as an argument, as the other servers take
their parts, so tests build the same server around a scripted model and call
it through FastMCP's in-memory client.

Run it, and leave it running, in its own terminal (D-71), or start all three
servers with scripts/start_mcp_servers.ps1:

    uv run python -m mcp_servers.citation_checker_mcp.server

It listens on http://127.0.0.1:8767/mcp, on this machine only.
"""

from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from langchain.chat_models import init_chat_model
from pydantic import Field

from mcp_servers.citation_checker_mcp.checking import CheckerError, ClaimChecker
from mcp_servers.citation_checker_mcp.config import (
    CitationCheckerConfig,
    load_citation_checker_config,
)
from shared.claim_check import ClaimCheck

SERVER_INSTRUCTIONS = (
    "Call check_claim with one factual claim and the passage it cites. It returns a "
    "verdict (supported, partially_supported, or unsupported), the supporting quote "
    "from the passage for a supported claim, and a one-sentence reason."
)
# Generous bounds that keep one request's prompt small: a claim is a sentence,
# a passage at most a few thousand characters (VRE_PASSAGE_MAX_CHARS is 1,500).
MAX_CLAIM_CHARS = 2_000
MAX_SOURCE_TEXT_CHARS = 20_000
REQUEST_TIMEOUT_SECONDS = 60


def create_server(checker: ClaimChecker) -> FastMCP:
    """Build citation-checker-mcp around the given checker."""
    checker_server = FastMCP(name="citation-checker-mcp", instructions=SERVER_INSTRUCTIONS)

    @checker_server.tool
    async def check_claim(
        claim: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_CLAIM_CHARS,
                description="One factual claim, readable on its own.",
            ),
        ],
        source_text: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_SOURCE_TEXT_CHARS,
                description="The passage the claim cites.",
            ),
        ],
    ) -> ClaimCheck:
        """Check whether the passage supports the claim: a verdict, a quote, and a reason."""
        if not claim.strip() or not source_text.strip():
            raise ToolError("claim and source_text must not be blank")
        try:
            return await checker.check(claim, source_text)
        except CheckerError as error:
            # D-75: a failure is an error with its reason, never a verdict, so
            # a quota or key problem cannot pass for the writer's mistake.
            raise ToolError(str(error)) from error

    return checker_server


def build_checker(server_config: CitationCheckerConfig) -> ClaimChecker:
    """The checker from the server's own settings (D-70, D-72).

    The chat model is built as the gateway builds its own (D-66): LangChain's
    init_chat_model, temperature 0, a single attempt in the client (this
    checker's retry is the only retry layer), a 60 s timeout. Building it
    sends no request.
    """
    chat_model = init_chat_model(
        server_config.citation_checker_model,
        model_provider=server_config.citation_checker_provider,
        temperature=0,
        max_retries=1,
        timeout=REQUEST_TIMEOUT_SECONDS,
        api_key=server_config.checker_api_key(),
    )
    return ClaimChecker(
        chat_model,
        model_name=server_config.citation_checker_model,
        requests_per_second=server_config.citation_checker_rps,
    )


def main() -> None:
    server_config = load_citation_checker_config()
    checker_server = create_server(build_checker(server_config))
    checker_server.run(
        transport="http",
        host=server_config.citation_checker_mcp_host,
        port=server_config.citation_checker_mcp_port,
        path="/mcp",
    )


if __name__ == "__main__":
    main()
