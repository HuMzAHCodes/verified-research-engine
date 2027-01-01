"""Check each claim against the passage it cites, a few at a time.

CONCEPT: capped-revise-loop, decisions 2 to 6 (D-78 to D-82). The critic hands
over the round's claims, each with the finding ids of the unit it came from;
this module checks every claim exactly once through citation-checker-mcp and
gives back one outcome per claim, in the same order (TC-VER-02).

- One claim per call (D-81): batching was measured and not adopted.
- At most `concurrency` calls in flight (D-82, VRE_CRITIC_CONCURRENCY): the
  server's limiter spaces requests 5 s apart and a reply takes about 15 s, so
  three in flight keep the limiter busy.
- Each check spends 1 from the run's budget (D-79), before it is sent.
- A claim citing two findings is checked once against both passages joined;
  a supported quote must then occur in one of the two passages on its own,
  never only across the join (D-78).
- A cited finding with no passage (a found=False finding) fails without a
  call: there is nothing to check against.

Failures, by kind (D-80):

- DailyQuotaUsedUp, or CitationCheckerUnavailable: no later check can pass,
  so the run stops with CriticError at once.
- Any other ClaimCheckError: that claim's outcome is unverified, reason
  "checker failed"; a revision cannot fix the checker, so the writer never
  sees it. Three of these in a row, in the order the checks finish, mean the
  checker is failing for a reason of its own (a bad key, say), and the run
  stops with CriticError: a circuit breaker.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Protocol

from graph.citation_checker_client import (
    CitationCheckerUnavailable,
    ClaimCheckError,
    DailyQuotaUsedUp,
)
from graph.run_budget import spend_check_request
from graph.state import Finding, Verdict
from shared.claim_check import MAX_CLAIM_CHARS, PASSING_VERDICT, ClaimCheck
from shared.text_matching import occurs_in, quote_is_substantive

logger = logging.getLogger(__name__)

# Failed checks in a row that stop the run (D-80).
CIRCUIT_BREAKER_FAILURES = 3
CHECKER_FAILED_REASON = "checker failed"
CLAIM_TOO_LONG_REASON = "claim is longer than the checker accepts"
NO_PASSAGE_REASON = "the cited finding has no passage"
# The server's reason for a quote that is not in the passage (FR-VER-03); the
# graph never imports mcp_servers/, so the words are repeated here and a test
# keeps the two equal.
QUOTE_NOT_FOUND_REASON = "quote not found in source"
# Between two joined passages, so neither runs into the other.
PASSAGE_SEPARATOR = "\n\n"


class CriticError(RuntimeError):
    """The critic cannot go on: the checker is unusable, out of quota, or failing repeatedly."""


class ClaimCheckerLike(Protocol):
    """What the checks need from CitationCheckerClient (a fake in tests)."""

    async def check_claim(self, claim: str, source_text: str) -> ClaimCheck: ...


@dataclass(frozen=True)
class ClaimToCheck:
    """One claim and the findings its unit cites."""

    text: str
    finding_ids: tuple[str, ...]


@dataclass(frozen=True)
class CheckOutcome:
    """What the check found for one claim."""

    verdict: Verdict
    quote: str = ""
    reason: str = ""
    unverified: bool = False


class CircuitBreaker:
    """Counts failed checks in a row; a passed check resets it (D-80)."""

    def __init__(self, failures_to_trip: int = CIRCUIT_BREAKER_FAILURES) -> None:
        self.failures_to_trip = failures_to_trip
        self.failures_in_a_row = 0

    def record_success(self) -> None:
        self.failures_in_a_row = 0

    def record_failure(self, error: ClaimCheckError) -> None:
        """Count one failed check; stop the run on the third in a row."""
        self.failures_in_a_row += 1
        if self.failures_in_a_row >= self.failures_to_trip:
            raise CriticError(
                f"{self.failures_in_a_row} claim checks failed in a row; the checker is "
                f"failing for a reason of its own, so the run stops (D-80). Last: {error}"
            ) from error


def passages_for(finding_ids: tuple[str, ...], findings_by_id: dict[str, Finding]) -> list[str]:
    """The non-empty passages of the cited findings, in citation order."""
    return [
        findings_by_id[finding_id].passage
        for finding_id in finding_ids
        if finding_id in findings_by_id and findings_by_id[finding_id].passage.strip()
    ]


def outcome_from_check(claim_check: ClaimCheck, passages: list[str]) -> CheckOutcome:
    """The checker's verdict, with the quote checked against each cited passage (D-78, D-95).

    Even for one passage, re-check the quote in the graph so an invented quote
    from a remote or faulty server is never accepted; for two passages, a quote
    that exists only across the join also fails here.
    """
    if claim_check.verdict == PASSING_VERDICT and (
        not quote_is_substantive(claim_check.quote)
        or not any(occurs_in(claim_check.quote, passage) for passage in passages)
    ):
        return CheckOutcome(verdict="unsupported", reason=QUOTE_NOT_FOUND_REASON)
    return CheckOutcome(
        verdict=claim_check.verdict, quote=claim_check.quote, reason=claim_check.reason
    )


async def check_claims(
    claims: list[ClaimToCheck],
    findings_by_id: dict[str, Finding],
    checker: ClaimCheckerLike,
    concurrency: int,
) -> list[CheckOutcome]:
    """One outcome per claim, in claim order; CriticError if the checker cannot go on."""
    call_slots = asyncio.Semaphore(concurrency)
    circuit_breaker = CircuitBreaker()
    # Set by the check that stops the run. A check waiting for a slot gets
    # it the moment the failing check releases it, before the TaskGroup's
    # cancellation reaches it, so it looks at this first and sends nothing.
    run_stopped = asyncio.Event()

    def stop_the_run(error: CriticError) -> CriticError:
        run_stopped.set()
        return error

    async def check_one(claim: ClaimToCheck) -> CheckOutcome:
        passages = passages_for(claim.finding_ids, findings_by_id)
        if not passages:
            return CheckOutcome(verdict="unsupported", reason=NO_PASSAGE_REASON)
        if len(claim.text) > MAX_CLAIM_CHARS:
            # Outside review F-7: an oversized unit checked whole cannot pass
            # the tool's input limit and is not a fault in the checker itself.
            return CheckOutcome(
                verdict="unsupported", reason=CLAIM_TOO_LONG_REASON, unverified=True
            )
        async with call_slots:
            if run_stopped.is_set():
                raise asyncio.CancelledError
            spend_check_request()
            try:
                claim_check = await checker.check_claim(
                    claim.text, PASSAGE_SEPARATOR.join(passages)
                )
            except (DailyQuotaUsedUp, CitationCheckerUnavailable) as error:
                raise stop_the_run(
                    CriticError(f"the claim checks cannot go on: {error}")
                ) from error
            except ClaimCheckError as error:
                logger.warning("claim check failed, marked unverified: %s", error)
                try:
                    circuit_breaker.record_failure(error)
                except CriticError as tripped:
                    raise stop_the_run(tripped) from error
                return CheckOutcome(
                    verdict="unsupported", reason=CHECKER_FAILED_REASON, unverified=True
                )
        circuit_breaker.record_success()
        return outcome_from_check(claim_check, passages)

    # A TaskGroup cancels the checks still running as soon as one raises, so
    # a stopped run sends no more requests. Unwrap CriticError (D-92, F-4).
    try:
        async with asyncio.TaskGroup() as task_group:
            check_tasks = [task_group.create_task(check_one(claim)) for claim in claims]
    except* CriticError as error_group:
        first_error = error_group.exceptions[0]
        raise first_error from first_error.__cause__
    return [check_task.result() for check_task in check_tasks]
