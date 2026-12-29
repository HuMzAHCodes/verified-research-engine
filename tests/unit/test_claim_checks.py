"""Running the round's claim checks (D-78 to D-82).

CONCEPT: capped-revise-loop. No server and no model: a fake checker answers
from a script, records what it was sent, and tracks how many calls were in
flight at once. These tests pin each claim checked once in claim order
(TC-VER-02), the limit on calls in flight, the budget spent per check,
joined passages for two findings, and what each failure means: stop the run,
or mark one claim unverified, with three in a row stopping the run
(TC-VER-06).
"""

import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from graph.citation_checker_client import (
    CitationCheckerClient,
    CitationCheckerUnavailable,
    ClaimCheckError,
    DailyQuotaUsedUp,
)
from graph.claim_checks import (
    CHECKER_FAILED_REASON,
    NO_PASSAGE_REASON,
    QUOTE_NOT_FOUND_REASON,
    CheckOutcome,
    ClaimToCheck,
    CriticError,
    check_claims,
)
from graph.llm import MODEL_CALL_BUDGET_KEY, ModelCallBudget, ModelCallBudgetExceeded
from graph.state import Finding
from mcp_servers.citation_checker_mcp import checking as server_checking
from mcp_servers.citation_checker_mcp.checking import ClaimChecker
from mcp_servers.citation_checker_mcp.server import create_server
from shared.claim_check import ClaimCheck
from tests.conftest import ScriptedModel

FINDINGS = {
    "Q1-F1": Finding(
        id="Q1-F1",
        sub_question_id="Q1",
        found=True,
        source_type="web",
        passage="Walmart accounted for approximately 85% of revenue.",
    ),
    "Q1-D1": Finding(
        id="Q1-D1",
        sub_question_id="Q1",
        found=True,
        source_type="document",
        passage="Our largest customer is Walmart.",
    ),
    "Q1-F2": Finding(id="Q1-F2", sub_question_id="Q1", found=False, source_type="web"),
}
SUPPORTED = ClaimCheck(verdict="supported", quote="approximately 85% of revenue", reason="R.")
UNSUPPORTED = ClaimCheck(verdict="unsupported", quote="", reason="Not stated.")


class FakeChecker:
    """Answers each call from its script: a ClaimCheck to return or an error to raise."""

    def __init__(self, *answers, reply_delay: float = 0.0) -> None:
        self.answers = list(answers)
        self.reply_delay = reply_delay
        self.sent: list[tuple[str, str]] = []
        self.in_flight = 0
        self.most_in_flight = 0

    async def check_claim(self, claim: str, source_text: str) -> ClaimCheck:
        self.sent.append((claim, source_text))
        answer = self.answers.pop(0)
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.reply_delay)
        finally:
            self.in_flight -= 1
        if isinstance(answer, Exception):
            raise answer
        return answer


def claim(text: str, *finding_ids: str) -> ClaimToCheck:
    return ClaimToCheck(text=text, finding_ids=finding_ids or ("Q1-F1",))


async def run_checks(claims, checker, concurrency=3, budget=None):
    """check_claims inside a run, as the critic calls it, with an optional budget."""

    async def call(_: object):
        return await check_claims(claims, FINDINGS, checker, concurrency)

    config = {"configurable": {MODEL_CALL_BUDGET_KEY: budget}} if budget else {}
    return await RunnableLambda(call).ainvoke(None, config=config)


async def test_each_claim_is_checked_once_and_outcomes_keep_claim_order():
    checker = FakeChecker(SUPPORTED, UNSUPPORTED, SUPPORTED)

    outcomes = await run_checks([claim("A."), claim("B."), claim("C.")], checker, concurrency=1)

    assert [outcome.verdict for outcome in outcomes] == ["supported", "unsupported", "supported"]
    assert [sent_claim for sent_claim, _ in checker.sent] == ["A.", "B.", "C."]
    assert checker.sent[0][1] == FINDINGS["Q1-F1"].passage


async def test_no_more_calls_are_in_flight_than_the_limit():
    checker = FakeChecker(*[SUPPORTED] * 7, reply_delay=0.01)

    outcomes = await run_checks([claim(f"Claim {n}.") for n in range(7)], checker, concurrency=3)

    assert len(outcomes) == 7
    assert checker.most_in_flight == 3


async def test_each_check_spends_one_request_from_the_runs_budget():
    budget = ModelCallBudget(limit=10)

    await run_checks([claim("A."), claim("B.")], FakeChecker(SUPPORTED, SUPPORTED), budget=budget)

    assert budget.requests_sent == 2


async def test_a_used_up_budget_stops_the_checks():
    budget = ModelCallBudget(limit=1)

    with pytest.raises(ExceptionGroup) as raised:
        await run_checks([claim("A."), claim("B.")], FakeChecker(SUPPORTED, SUPPORTED), 1, budget)

    assert raised.group_contains(ModelCallBudgetExceeded)


async def test_a_finding_without_a_passage_fails_without_a_call():
    checker = FakeChecker()

    outcomes = await run_checks([claim("A.", "Q1-F2")], checker)

    assert outcomes == [CheckOutcome(verdict="unsupported", reason=NO_PASSAGE_REASON)]
    assert checker.sent == []


async def test_two_findings_are_checked_once_against_both_passages_joined():
    quote_in_second = ClaimCheck(
        verdict="supported", quote="largest customer is Walmart", reason="R."
    )
    checker = FakeChecker(quote_in_second)

    outcomes = await run_checks(
        [claim("Walmart is the largest customer.", "Q1-F1", "Q1-D1")], checker
    )

    assert outcomes[0].verdict == "supported"
    sent_passage = checker.sent[0][1]
    assert FINDINGS["Q1-F1"].passage in sent_passage
    assert FINDINGS["Q1-D1"].passage in sent_passage


async def test_a_quote_that_exists_only_across_the_join_is_refused():
    # The end of the first passage and the start of the second, joined.
    across_the_join = ClaimCheck(verdict="supported", quote="revenue. Our largest", reason="R.")
    checker = FakeChecker(across_the_join)

    outcomes = await run_checks([claim("A claim.", "Q1-F1", "Q1-D1")], checker)

    assert outcomes == [CheckOutcome(verdict="unsupported", reason=QUOTE_NOT_FOUND_REASON)]


async def test_a_single_passage_quote_is_checked_in_the_graph_too():
    # Outside test review F-12, D-95: single-passage quotes are checked in the graph too.
    invented = ClaimCheck(verdict="supported", quote="accounted for 99% of revenue", reason="R.")
    outcomes = await run_checks([claim("A.")], FakeChecker(invented))

    assert outcomes == [CheckOutcome(verdict="unsupported", reason=QUOTE_NOT_FOUND_REASON)]


def test_the_quote_reason_is_the_servers_own_words():
    assert QUOTE_NOT_FOUND_REASON == server_checking.QUOTE_NOT_FOUND_REASON


async def test_one_failed_check_marks_its_claim_unverified_and_the_rest_go_on():
    checker = FakeChecker(SUPPORTED, ClaimCheckError("retries used up"), SUPPORTED)

    outcomes = await run_checks([claim("A."), claim("B."), claim("C.")], checker, concurrency=1)

    assert outcomes[1] == CheckOutcome(
        verdict="unsupported", reason=CHECKER_FAILED_REASON, unverified=True
    )
    assert outcomes[0].verdict == outcomes[2].verdict == "supported"


async def test_a_passed_check_resets_the_count_of_failures_in_a_row():
    failure = ClaimCheckError("retries used up")
    checker = FakeChecker(failure, failure, SUPPORTED, failure, failure)

    outcomes = await run_checks([claim(f"{n}.") for n in range(5)], checker, concurrency=1)

    assert sum(outcome.unverified for outcome in outcomes) == 4


async def test_three_failed_checks_in_a_row_stop_the_run():
    failure = ClaimCheckError("401 bad key")
    checker = FakeChecker(failure, failure, failure, SUPPORTED)

    with pytest.raises(CriticError, match="3 claim checks failed in a row"):
        await run_checks([claim(f"{n}.") for n in range(4)], checker, concurrency=1)

    # The fourth claim was never sent.
    assert len(checker.sent) == 3


@pytest.mark.parametrize(
    "error",
    [
        DailyQuotaUsedUp("P-08: the daily quota is used up"),
        CitationCheckerUnavailable("citation-checker-mcp stopped answering"),
    ],
    ids=["used-up quota", "server unavailable"],
)
async def test_a_used_up_quota_or_a_dead_server_stops_the_run_at_once(error):
    checker = FakeChecker(error, SUPPORTED)

    with pytest.raises(CriticError, match="cannot go on"):
        await run_checks([claim("A."), claim("B.")], checker, concurrency=1)

    assert len(checker.sent) == 1


async def test_a_claim_longer_than_the_server_accepts_does_not_trip_the_breaker():
    # Outside test review F-7: an oversized unit checked whole must not trip the circuit breaker.
    server = create_server(ClaimChecker(ScriptedModel(), model_name="m", requests_per_second=1000))
    long_claim = "Revenue grew " + "very " * 500 + "fast."
    async with CitationCheckerClient.connect(server) as checker:
        outcomes = await check_claims([claim(long_claim)] * 3, FINDINGS, checker, 1)

    assert len(outcomes) == 3
    assert all(
        outcome.unverified and outcome.reason != CHECKER_FAILED_REASON for outcome in outcomes
    )
