"""The graph's side of citation-checker-mcp: check one claim against its passage.

CONCEPT: claim-verification (D-70, D-71, D-75). The critic (next concept)
never imports anything from mcp_servers/; it reaches the checker only through
this client, so the server can move (Phase 11) by changing
VRE_CITATION_CHECKER_MCP_URL.

CitationCheckerClient wraps FastMCP's own Client, as McpToolbox does for
search-mcp and PdfParserClient for pdf-parser-mcp (D-34). It is a client of
its own, not a method on McpToolbox: the checker is another server, with its
own address and lifetime, and the critic is its only user. One connection
serves a run's checks:

    async with CitationCheckerClient.connect(settings.vre_citation_checker_mcp_url) as checker:
        claim_check = await checker.check_claim(claim, source_text)

Failures come as one exception family, ClaimCheckError, in two kinds:

- ClaimCheckError itself: the server answered with a reason, and this check
  failed (the model's daily quota used up, retries used up, a bad key). Never
  a verdict (D-75): the critic decides what a failed check means.
- CitationCheckerUnavailable, a subclass: the server cannot be used at all
  (not running, stopped answering, missing its tool, wrong shape).
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from langsmith import traceable
from pydantic import ValidationError

from graph.mcp_client import server_label_for
from shared.claim_check import ClaimCheck

CHECK_TOOL_NAME = "check_claim"
# A check is one model request, two with its schema retry, and the server may
# wait up to a minute for a rate limit between retries (D-55): three minutes
# covers its worst case. Only a server that has stopped answering reaches it.
CALL_TIMEOUT_SECONDS = 180.0
START_SERVER_COMMAND = "uv run python -m mcp_servers.citation_checker_mcp.server"


class ClaimCheckError(RuntimeError):
    """citation-checker-mcp could not check this claim; the message is the server's reason."""


class CitationCheckerUnavailable(ClaimCheckError):
    """citation-checker-mcp cannot be used; the message says why and what to do."""


def without_self(inputs: dict[str, Any]) -> dict[str, Any]:
    """Keep the client object itself out of the trace; show only the arguments."""
    return {name: value for name, value in inputs.items() if name != "self"}


class CitationCheckerClient:
    """One open MCP connection to citation-checker-mcp."""

    def __init__(self, mcp_client: Client, server_label: str) -> None:
        self._mcp_client = mcp_client
        self._server_label = server_label

    @classmethod
    @asynccontextmanager
    async def connect(
        cls,
        server: str | FastMCP,
        *,
        call_timeout_seconds: float = CALL_TIMEOUT_SECONDS,
    ) -> AsyncIterator["CitationCheckerClient"]:
        """Open the connection, check the tool, and close it when the block ends.

        `server` is the server's address, or in tests the server object itself,
        which FastMCP's client then reaches in memory.
        """
        server_label = server_label_for(server)
        mcp_client = Client(server, timeout=call_timeout_seconds)
        # As in McpToolbox: a failure to connect is told apart from an error
        # raised later by the caller's own code inside the `async with` block.
        async with AsyncExitStack() as exit_stack:
            try:
                await exit_stack.enter_async_context(mcp_client)
            except Exception as error:
                raise CitationCheckerUnavailable(
                    f"cannot connect to citation-checker-mcp at {server_label}; "
                    f"start it with: {START_SERVER_COMMAND}"
                ) from error
            checker = cls(mcp_client, server_label)
            await checker.check_server_offers_the_tool()
            yield checker

    async def check_server_offers_the_tool(self) -> None:
        """Fail before any claim is checked: the server must offer check_claim."""
        try:
            offered_tools = await self._mcp_client.list_tools()
        except Exception as error:
            raise CitationCheckerUnavailable(
                f"citation-checker-mcp at {self._server_label} did not list its tools: "
                f"{type(error).__name__}"
            ) from error
        if CHECK_TOOL_NAME not in {tool.name for tool in offered_tools}:
            raise CitationCheckerUnavailable(
                f"citation-checker-mcp at {self._server_label} is missing the tool "
                f"{CHECK_TOOL_NAME}; is it the right server?"
            )

    # D-75: each check is a tool run in the LangSmith trace, with the claim,
    # the passage, and the verdict, quote, and reason that came back.
    @traceable(run_type="tool", name=CHECK_TOOL_NAME, process_inputs=without_self)
    async def check_claim(self, claim: str, source_text: str) -> ClaimCheck:
        """The checked verdict for one claim and the passage it cites."""
        try:
            call_result = await self._mcp_client.call_tool(
                CHECK_TOOL_NAME, {"claim": claim, "source_text": source_text}
            )
        except ToolError as error:
            # The server answered with a reason: this check failed.
            raise ClaimCheckError(str(error)) from error
        except Exception as error:
            # No answer at all: a lost connection or the call's time limit.
            raise CitationCheckerUnavailable(
                f"citation-checker-mcp at {self._server_label} stopped answering during "
                f"{CHECK_TOOL_NAME}: {type(error).__name__}"
            ) from error
        try:
            return ClaimCheck.model_validate(call_result.structured_content)
        except ValidationError as error:
            raise CitationCheckerUnavailable(
                f"citation-checker-mcp at {self._server_label} returned an unexpected result "
                f"for {CHECK_TOOL_NAME}: {error.error_count()} problems"
            ) from error
