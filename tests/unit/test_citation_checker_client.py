"""Tests of CitationCheckerClient against the real citation-checker-mcp, in memory.

CONCEPT: claim-verification (D-71, D-75). The client talks to the server
built by create_server(), reached through FastMCP's in-memory transport, so
the whole MCP path runs (tool listing, tool call, error envelopes) with no
port and no model: the checker wraps a ScriptedModel.
"""

import pytest
from fastmcp import FastMCP

from graph.citation_checker_client import (
    CitationCheckerClient,
    CitationCheckerUnavailable,
    ClaimCheckError,
)
from mcp_servers.citation_checker_mcp.checking import QUOTE_NOT_FOUND_REASON, ClaimChecker
from mcp_servers.citation_checker_mcp.server import create_server
from shared.claim_check import ClaimCheck
from tests.conftest import ScriptedModel
from tests.unit.test_vendor_errors import gemini_per_day

PASSAGE = "Walmart accounted for approximately 85% of our total revenue in fiscal 2025."
CLAIM = "Walmart accounted for about 85% of Symbotic's revenue in fiscal 2025."


def checker_server(*replies) -> FastMCP:
    model = ScriptedModel(scripted_replies=list(replies))
    return create_server(ClaimChecker(model, model_name="m", requests_per_second=1000))


async def test_a_claim_comes_back_as_a_checked_claim_check():
    server = checker_server(
        {"verdict": "supported", "quote": "approximately 85% of our total revenue", "reason": "R."}
    )

    async with CitationCheckerClient.connect(server) as checker:
        claim_check = await checker.check_claim(CLAIM, PASSAGE)

    assert claim_check == ClaimCheck(
        verdict="supported", quote="approximately 85% of our total revenue", reason="R."
    )


async def test_the_quote_check_runs_on_the_server_before_the_reply_comes_back():
    server = checker_server({"verdict": "supported", "quote": "about 90%", "reason": "R."})

    async with CitationCheckerClient.connect(server) as checker:
        claim_check = await checker.check_claim(CLAIM, PASSAGE)

    assert (claim_check.verdict, claim_check.reason) == ("unsupported", QUOTE_NOT_FOUND_REASON)


async def test_a_failed_check_is_a_claim_check_error_with_the_servers_reason():
    # D-75: never a verdict; the critic decides what a failed check means.
    server = checker_server(gemini_per_day())

    async with CitationCheckerClient.connect(server) as checker:
        with pytest.raises(ClaimCheckError, match="the daily quota is used up") as raised:
            await checker.check_claim(CLAIM, PASSAGE)

    # The server answered, so the server itself is still usable.
    assert not isinstance(raised.value, CitationCheckerUnavailable)


async def test_a_server_without_check_claim_is_refused_before_any_check():
    wrong_server = FastMCP(name="not-the-checker")

    @wrong_server.tool
    def something_else() -> str:
        return "no"

    with pytest.raises(CitationCheckerUnavailable, match="is missing the tool check_claim"):
        async with CitationCheckerClient.connect(wrong_server):
            pass


async def test_a_server_that_is_not_running_names_the_start_command():
    # Port 9 (discard) is never an MCP server; the connection fails at once.
    with pytest.raises(CitationCheckerUnavailable) as raised:
        async with CitationCheckerClient.connect(
            "http://127.0.0.1:9/mcp?token=secret", call_timeout_seconds=2
        ):
            pass

    message = str(raised.value)
    assert "uv run python -m mcp_servers.citation_checker_mcp.server" in message
    # D-63: the address is named without its query, where a token could be.
    assert "secret" not in message
    assert "http://127.0.0.1:9/mcp" in message


async def test_a_reply_of_the_wrong_shape_makes_the_server_unusable():
    odd_server = FastMCP(name="odd-checker")

    @odd_server.tool
    def check_claim(claim: str, source_text: str) -> dict:
        return {"verdict": "maybe", "reason": "R."}

    async with CitationCheckerClient.connect(odd_server) as checker:
        with pytest.raises(CitationCheckerUnavailable, match="unexpected result"):
            await checker.check_claim(CLAIM, PASSAGE)
