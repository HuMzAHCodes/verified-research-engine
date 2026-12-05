"""P-08b's reply contract: one check per claim, matched by number in code.

CONCEPT: capped-revise-loop, decision 5 (D-81). checks_in_claim_order is the
only way a batched reply becomes verdicts, so these tests pin what it accepts
(every claim once, in any order) and what it refuses (a claim skipped,
checked twice, or a number that was never given). TC-VER-02: each cited claim
is checked once.
"""

import pytest

from shared.claim_check import (
    MAX_CLAIMS_PER_CHECK,
    ClaimCheck,
    ClaimChecks,
    ClaimNumbersMismatch,
    NumberedClaimCheck,
    checks_in_claim_order,
)


def numbered_check(claim_number: int, verdict: str = "unsupported") -> NumberedClaimCheck:
    quote = f"quote {claim_number}" if verdict == "supported" else ""
    return NumberedClaimCheck(
        claim_number=claim_number, verdict=verdict, quote=quote, reason=f"reason {claim_number}"
    )


def test_checks_come_back_in_claim_order_whatever_order_the_model_wrote():
    reply = ClaimChecks(
        checks=[
            numbered_check(3, "partially_supported"),
            numbered_check(1, "supported"),
            numbered_check(2),
        ]
    )

    ordered_checks = checks_in_claim_order(reply, claim_count=3)

    assert ordered_checks == [
        ClaimCheck(verdict="supported", quote="quote 1", reason="reason 1"),
        ClaimCheck(verdict="unsupported", quote="", reason="reason 2"),
        ClaimCheck(verdict="partially_supported", quote="", reason="reason 3"),
    ]
    # The numbers are dropped: the position in the list is the claim.
    assert all(type(check) is ClaimCheck for check in ordered_checks)


def test_a_skipped_claim_is_refused():
    reply = ClaimChecks(checks=[numbered_check(1), numbered_check(3)])

    with pytest.raises(ClaimNumbersMismatch, match=r"no check for claims \[2\]"):
        checks_in_claim_order(reply, claim_count=3)


def test_a_claim_checked_twice_is_refused():
    reply = ClaimChecks(checks=[numbered_check(1), numbered_check(1, "supported")])

    with pytest.raises(ClaimNumbersMismatch, match="claim 1 was checked more than once"):
        checks_in_claim_order(reply, claim_count=2)


def test_a_number_that_was_never_given_is_refused():
    reply = ClaimChecks(checks=[numbered_check(1), numbered_check(2), numbered_check(7)])

    with pytest.raises(ClaimNumbersMismatch, match=r"not given \[7\]"):
        checks_in_claim_order(reply, claim_count=2)


def test_an_empty_reply_names_every_claim_as_missing():
    with pytest.raises(ClaimNumbersMismatch, match=r"no check for claims \[1, 2\]"):
        checks_in_claim_order(ClaimChecks(checks=[]), claim_count=2)


def test_the_batch_size_is_the_checker_sets_largest_group():
    # D-81: P-08b is measured on groups of up to 6 claims; a larger limit
    # would send batches the measurement never covered.
    assert MAX_CLAIMS_PER_CHECK == 6
