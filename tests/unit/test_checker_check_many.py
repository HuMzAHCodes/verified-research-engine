"""ClaimChecker.check_many: several claims, one passage, one P-08b call.

CONCEPT: capped-revise-loop, decision 5 (D-81). No model is called: the
checker wraps a ScriptedModel whose dict replies become the ClaimChecks tool
call. These tests pin what batching must keep from the single check: one
verdict per claim in claim order (TC-VER-02), the quote check on every claim
(TC-VER-03), wrong claim numbers treated as a reply that does not fit, and
the same retries and failures as P-08.
"""

import pytest

import mcp_servers.citation_checker_mcp.checking
from mcp_servers.citation_checker_mcp.checking import (
    QUOTE_NOT_FOUND_REASON,
    CheckerError,
    ClaimChecker,
)
from shared.claim_check import ClaimCheck
from tests.conftest import ScriptedModel, http_error
from tests.unit.test_vendor_errors import gemini_per_day, gemini_per_minute

PASSAGE = (
    "Walmart, our largest customer, accounted for approximately 85% of our total "
    "revenue in the fiscal year ended September 27, 2025."
)
CLAIMS = [
    "Walmart is Symbotic's largest customer.",
    "Walmart accounted for approximately 90% of Symbotic's total revenue.",
    "Symbotic's fiscal year ended on September 27, 2025.",
]
LARGEST_CUSTOMER = {
    "claim_number": 1,
    "verdict": "supported",
    "quote": "Walmart, our largest customer",
    "reason": "The passage names Walmart as the largest customer.",
}
WRONG_SHARE = {
    "claim_number": 2,
    "verdict": "partially_supported",
    "quote": "",
    "reason": "The passage gives 85%, not 90%.",
}
FISCAL_YEAR = {
    "claim_number": 3,
    "verdict": "supported",
    "quote": "the fiscal year ended September 27, 2025",
    "reason": "The passage states the fiscal year end.",
}
ALL_THREE = {"checks": [LARGEST_CUSTOMER, WRONG_SHARE, FISCAL_YEAR]}


@pytest.fixture
def recorded_waits(monkeypatch) -> list[float]:
    """The waits the checker asks for before retries, recorded instead of slept."""
    waits: list[float] = []

    async def record_wait(wait_seconds: float) -> None:
        waits.append(wait_seconds)

    monkeypatch.setattr(mcp_servers.citation_checker_mcp.checking, "wait_before_retry", record_wait)
    return waits


def checker_answering(*replies) -> tuple[ClaimChecker, ScriptedModel]:
    model = ScriptedModel(scripted_replies=list(replies))
    return ClaimChecker(model, model_name="gemini-3.1-flash-lite", requests_per_second=1000), model


async def test_one_call_gives_one_checked_verdict_per_claim_in_claim_order():
    # Written out of order on purpose: the numbers, not the order, decide.
    checker, model = checker_answering({"checks": [FISCAL_YEAR, LARGEST_CUSTOMER, WRONG_SHARE]})

    checked = await checker.check_many(CLAIMS, PASSAGE)

    assert [check.verdict for check in checked] == [
        "supported",
        "partially_supported",
        "supported",
    ]
    assert checked[1] == ClaimCheck(
        verdict="partially_supported", quote="", reason=WRONG_SHARE["reason"]
    )
    # One request, holding every claim and the passage.
    assert len(model.received_conversations) == 1
    prompt_text = model.received_conversations[0][-1].content
    assert all(claim in prompt_text for claim in CLAIMS)
    assert PASSAGE in prompt_text


async def test_the_quote_check_runs_on_every_claim_of_the_batch():
    invented_quote = {**FISCAL_YEAR, "quote": "the fiscal year ended September 30, 2025"}
    checker, _ = checker_answering({"checks": [LARGEST_CUSTOMER, WRONG_SHARE, invented_quote]})

    checked = await checker.check_many(CLAIMS, PASSAGE)

    assert checked[0].verdict == "supported"
    assert (checked[2].verdict, checked[2].reason) == ("unsupported", QUOTE_NOT_FOUND_REASON)


async def test_a_skipped_claim_gets_one_retry_with_the_mismatch_shown():
    checker, model = checker_answering({"checks": [LARGEST_CUSTOMER, FISCAL_YEAR]}, ALL_THREE)

    checked = await checker.check_many(CLAIMS, PASSAGE)

    assert len(checked) == 3
    repair_message = model.received_conversations[1][-1].content
    assert "did not fit the required ClaimChecks format" in repair_message
    assert "no check for claims [2]" in repair_message


async def test_wrong_claim_numbers_twice_fail_the_call():
    twice_claim_one = {
        "checks": [LARGEST_CUSTOMER, {**WRONG_SHARE, "claim_number": 1}, FISCAL_YEAR]
    }
    checker, _ = checker_answering(twice_claim_one, twice_claim_one)

    with pytest.raises(CheckerError, match="did not fit ClaimChecks after 2 tries"):
        await checker.check_many(CLAIMS, PASSAGE)


async def test_a_reply_that_is_not_structured_gets_the_same_one_retry():
    checker, _ = checker_answering("All three are supported.", ALL_THREE)

    checked = await checker.check_many(CLAIMS, PASSAGE)

    assert len(checked) == 3


async def test_a_per_minute_limit_is_waited_out_as_for_one_claim(recorded_waits):
    checker, model = checker_answering(gemini_per_minute("39s"), ALL_THREE)

    checked = await checker.check_many(CLAIMS, PASSAGE)

    assert len(checked) == 3
    assert recorded_waits == [39.0]
    assert len(model.received_conversations) == 2


async def test_a_used_up_daily_quota_fails_at_once_naming_p08b(recorded_waits):
    checker, model = checker_answering(gemini_per_day(), ALL_THREE)

    with pytest.raises(CheckerError) as raised:
        await checker.check_many(CLAIMS, PASSAGE)

    assert "P-08b" in str(raised.value)
    assert "the daily quota is used up" in str(raised.value)
    assert len(model.received_conversations) == 1
    assert recorded_waits == []


async def test_a_server_error_on_every_attempt_fails_after_three(recorded_waits):
    checker, model = checker_answering(http_error(503), http_error(503), http_error(503))

    with pytest.raises(CheckerError, match="failed after 3 attempts"):
        await checker.check_many(CLAIMS, PASSAGE)

    assert len(model.received_conversations) == 3


@pytest.mark.parametrize("claim_count", [0, 7])
async def test_no_claims_or_more_than_six_is_refused_without_a_model_call(claim_count):
    checker, model = checker_answering()

    with pytest.raises(ValueError, match="1 to 6 claims"):
        await checker.check_many(["A claim."] * claim_count, PASSAGE)

    assert model.received_conversations == []
