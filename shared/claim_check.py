"""ClaimCheck, ClaimChecks, CheckedClaims: what citation-checker-mcp returns.

CONCEPT: claim-verification (D-70, D-74). The schema is the contract between
the server, which asks the model for it (P-08), and the graph's MCP client,
which reads it back; it lives in shared/ so both use one definition and
neither imports the other. Defined in PROMPTS.md, P-08.

CONCEPT: capped-revise-loop, decision 5 (D-81). P-08b checks up to
MAX_CLAIMS_PER_CHECK claims that cite one passage in a single call and
returns one numbered check per claim (ClaimChecks). The model numbers its
checks, but code decides whether the numbers are right: checks_in_claim_order
accepts a reply only if it holds exactly one check for each claim given, so a
skipped, repeated, or invented number can never leave a claim unchecked or
give one claim another's verdict. The check_claims tool returns the accepted
checks as CheckedClaims, in claim order, without the numbers.
"""

from typing import Literal

from pydantic import BaseModel, Field

# The only verdict that passes; partially_supported fails like unsupported,
# with its reason (PROMPTS.md, P-08).
PASSING_VERDICT = "supported"
# The most claims one check_claims call may carry: the checker set's largest
# group of claims citing one passage, the size P-08b is measured at (D-81).
MAX_CLAIMS_PER_CHECK = 6
# Generous upper bound for one claim passed to citation-checker-mcp (F-7).
MAX_CLAIM_CHARS = 2_000
# CONCEPT: capped-revise-loop, decision 4 (D-80). The fixed words the server
# puts in a tool error when the model's daily quota is used up, and the words
# the graph's client looks for to tell that failure apart from one failed
# check. One constant on both sides, so the wording cannot drift: code reads
# code's own message here, never a model's text.
DAILY_QUOTA_USED_UP = "the daily quota is used up"


class ClaimCheck(BaseModel):
    verdict: Literal["supported", "partially_supported", "unsupported"]
    quote: str = Field(
        default="", description="Words copied from the passage that support the claim."
    )
    reason: str = Field(description="One sentence explaining the verdict.")


class NumberedClaimCheck(ClaimCheck):
    claim_number: int = Field(description="The number of the claim this check is for.")


class ClaimChecks(BaseModel):
    checks: list[NumberedClaimCheck]


class CheckedClaims(BaseModel):
    """What the check_claims tool returns: one checked verdict per claim, in claim order.

    An object around the list, not a bare list, because an MCP tool's
    structured result is an object; the position in the list is the claim.
    """

    checks: list[ClaimCheck]


class ClaimNumbersMismatch(ValueError):
    """A P-08b reply did not give exactly one check for each claim it was given."""


def checks_in_claim_order(claim_checks: ClaimChecks, claim_count: int) -> list[ClaimCheck]:
    """The reply's checks in claim order, one per claim, or ClaimNumbersMismatch.

    Claims are numbered from 1 in the prompt. The numbers must be exactly
    1 to claim_count, each once; the order the model wrote them in does not
    matter. The numbers are dropped from what is returned: the position in
    the list is the claim.
    """
    checks_by_number: dict[int, NumberedClaimCheck] = {}
    for numbered_check in claim_checks.checks:
        if numbered_check.claim_number in checks_by_number:
            raise ClaimNumbersMismatch(
                f"claim {numbered_check.claim_number} was checked more than once"
            )
        checks_by_number[numbered_check.claim_number] = numbered_check

    expected_numbers = set(range(1, claim_count + 1))
    missing_numbers = sorted(expected_numbers - checks_by_number.keys())
    unknown_numbers = sorted(checks_by_number.keys() - expected_numbers)
    if missing_numbers or unknown_numbers:
        problems = []
        if missing_numbers:
            problems.append(f"no check for claims {missing_numbers}")
        if unknown_numbers:
            problems.append(f"checks for claims that were not given {unknown_numbers}")
        raise ClaimNumbersMismatch("; ".join(problems))

    return [
        ClaimCheck(
            verdict=checks_by_number[claim_number].verdict,
            quote=checks_by_number[claim_number].quote,
            reason=checks_by_number[claim_number].reason,
        )
        for claim_number in range(1, claim_count + 1)
    ]
