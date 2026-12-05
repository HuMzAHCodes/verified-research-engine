"""The check_claims tool, reached through FastMCP's in-memory client.

CONCEPT: capped-revise-loop, decision 5 (D-81). No model is called: the
server is built around a checker that wraps a ScriptedModel. These tests pin
the tool's contract (API_REFERENCE.md): one checked verdict per claim in
claim order (TC-VER-02), refusals before any model call, and failures as
tool errors, never verdicts (D-75), so the critic can fall back to single
checks.
"""

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import mcp_servers.citation_checker_mcp.checking
from mcp_servers.citation_checker_mcp.checking import QUOTE_NOT_FOUND_REASON, ClaimChecker
from mcp_servers.citation_checker_mcp.server import MAX_CLAIM_CHARS, create_server
from shared.claim_check import CheckedClaims, ClaimCheck
from tests.conftest import ScriptedModel
from tests.unit.test_vendor_errors import gemini_per_day

PASSAGE = (
    "Walmart, our largest customer, accounted for approximately 85% of our total "
    "revenue in the fiscal year ended September 27, 2025."
)
CLAIMS = [
    "Walmart is Symbotic's largest customer.",
    "Walmart accounted for approximately 90% of Symbotic's total revenue.",
]
TWO_CHECKS = {
    "checks": [
        {
            "claim_number": 2,
            "verdict": "partially_supported",
            "quote": "",
            "reason": "The passage gives 85%, not 90%.",
        },
        {
            "claim_number": 1,
            "verdict": "supported",
            "quote": "Walmart, our largest customer",
            "reason": "The passage names Walmart as the largest customer.",
        },
    ]
}


@pytest.fixture(autouse=True)
def no_real_waits(monkeypatch):
    """Retries in these tests never sleep."""

    async def skip_wait(wait_seconds: float) -> None:
        return None

    monkeypatch.setattr(mcp_servers.citation_checker_mcp.checking, "wait_before_retry", skip_wait)


def server_answering(*replies) -> tuple[object, ScriptedModel]:
    model = ScriptedModel(scripted_replies=list(replies))
    checker = ClaimChecker(model, model_name="gemini-3.1-flash-lite", requests_per_second=1000)
    return create_server(checker), model


async def test_check_claims_returns_one_checked_verdict_per_claim_in_order():
    checker_server, model = server_answering(TWO_CHECKS)

    async with Client(checker_server) as client:
        result = await client.call_tool("check_claims", {"claims": CLAIMS, "source_text": PASSAGE})

    checked = CheckedClaims.model_validate(result.structured_content)
    assert [check.verdict for check in checked.checks] == ["supported", "partially_supported"]
    assert checked.checks[0] == ClaimCheck(
        verdict="supported",
        quote="Walmart, our largest customer",
        reason="The passage names Walmart as the largest customer.",
    )
    assert len(model.received_conversations) == 1


async def test_an_invented_quote_comes_back_unsupported_through_the_tool():
    invented = {
        "checks": [
            {**TWO_CHECKS["checks"][1], "quote": "Walmart, our only customer"},
            TWO_CHECKS["checks"][0],
        ]
    }
    checker_server, _ = server_answering(invented)

    async with Client(checker_server) as client:
        result = await client.call_tool("check_claims", {"claims": CLAIMS, "source_text": PASSAGE})

    first_check = CheckedClaims.model_validate(result.structured_content).checks[0]
    assert (first_check.verdict, first_check.reason) == ("unsupported", QUOTE_NOT_FOUND_REASON)


async def test_the_server_offers_both_tools():
    checker_server, _ = server_answering()

    async with Client(checker_server) as client:
        offered_tools = {tool.name for tool in await client.list_tools()}

    assert {"check_claim", "check_claims"} <= offered_tools


@pytest.mark.parametrize(
    "arguments",
    [
        {"claims": [], "source_text": PASSAGE},
        {"claims": ["A claim."] * 7, "source_text": PASSAGE},
        {"claims": [CLAIMS[0], "   "], "source_text": PASSAGE},
        {"claims": [CLAIMS[0], ""], "source_text": PASSAGE},
        {"claims": CLAIMS, "source_text": "  "},
        {"claims": ["x" * (MAX_CLAIM_CHARS + 1)], "source_text": PASSAGE},
    ],
    ids=["no claims", "seven claims", "blank claim", "empty claim", "blank passage", "long claim"],
)
async def test_bad_arguments_are_refused_without_a_model_call(arguments):
    checker_server, model = server_answering()

    async with Client(checker_server) as client:
        with pytest.raises(ToolError):
            await client.call_tool("check_claims", arguments)

    assert model.received_conversations == []


async def test_a_used_up_daily_quota_reaches_the_client_as_a_tool_error():
    # D-75: an error, never a verdict, so a quota problem cannot pass for the writer's mistake.
    checker_server, _ = server_answering(gemini_per_day())

    async with Client(checker_server) as client:
        with pytest.raises(ToolError, match="the daily quota is used up"):
            await client.call_tool("check_claims", {"claims": CLAIMS, "source_text": PASSAGE})


async def test_claim_numbers_still_wrong_after_the_retry_are_a_tool_error():
    # D-81: the critic then checks this group with check_claim, one claim at a time.
    one_check_only = {"checks": [TWO_CHECKS["checks"][1]]}
    checker_server, _ = server_answering(one_check_only, one_check_only)

    async with Client(checker_server) as client:
        with pytest.raises(ToolError, match="did not fit ClaimChecks after 2 tries"):
            await client.call_tool("check_claims", {"claims": CLAIMS, "source_text": PASSAGE})
