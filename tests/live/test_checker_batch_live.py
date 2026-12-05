"""Live measurement: does check_claims judge as well as one claim per call?

CONCEPT: capped-revise-loop, decision 5 (D-81). Runs only on request
(`uv run pytest -m live`), never in CI. Needs citation-checker-mcp running
with the check_claims tool (scripts/start_mcp_servers.ps1, restarted after
the tool was added); skipped, with the start command, if nothing listens.

The checker set's 26 cases cite 9 passages (6, 5, 4, 3, 3, 2, 1, 1, 1
claims). Each passage's claims go to check_claims in one call, at most
MAX_CLAIMS_PER_CHECK a call: 9 requests to gemini-3.1-flash-lite instead of
26. The single-check baseline is the
claim-verification run: 25 of 26 exact, 26 of 26 pass or fail, none wrongly
approved. D-81's gate: batching is adopted only if it reaches at least 25 of
26 exact, 26 of 26 pass or fail, and approves nothing it should fail.

It prints what "What we measured" needs and the gate's answer, ADOPT or DO
NOT ADOPT. Like the single-check run, it asserts only what must never happen:
a case that must fail coming back "supported". The adoption itself is
recorded by hand, from the printed report.

Measured in Phase 5: 22 of 26 exact, 24 of 26 pass or fail, C18 approved, so
batching was not adopted (D-81) and the critic checks one claim per call. The
test is marked xfail: it still runs and prints its report for a later
re-measurement (a new checker model or P-08b version), without turning the
live suite red while the known result stands. If it ever passes, pytest
reports it as XPASS: the cue to re-run the gate and revisit D-81.
"""

import time
from collections import Counter

import pytest
from fastmcp import Client

from graph.citation_checker_client import START_SERVER_COMMAND
from settings import settings
from shared.claim_check import MAX_CLAIMS_PER_CHECK, PASSING_VERDICT, CheckedClaims
from tests.live.test_mcp_client_live import server_is_listening
from tests.unit.test_checker_set import load_checker_set

pytestmark = pytest.mark.live

BATCH_TOOL_NAME = "check_claims"
# The single-check baseline (claim-verification, What we measured) and D-81's gate.
BASELINE_EXACT = 25
GATE_EXACT_AT_LEAST = 25
CALL_TIMEOUT_SECONDS = 180


def groups_by_passage(cases: list[dict]) -> list[list[dict]]:
    """The cases grouped by the passage they cite, in first-seen order, at most six a group."""
    cases_by_passage: dict[str, list[dict]] = {}
    for case in cases:
        cases_by_passage.setdefault(case["source_text"], []).append(case)
    groups = []
    for passage_cases in cases_by_passage.values():
        for start in range(0, len(passage_cases), MAX_CLAIMS_PER_CHECK):
            groups.append(passage_cases[start : start + MAX_CLAIMS_PER_CHECK])
    return groups


@pytest.mark.xfail(reason="P-08b not adopted: approved C18 on the checker set (D-81)", strict=False)
async def test_check_claims_against_the_single_checks_on_the_checker_set():
    server_url = settings.vre_citation_checker_mcp_url
    if not server_is_listening(server_url):
        pytest.skip(
            f"citation-checker-mcp is not running at {server_url}; start it with: "
            f"{START_SERVER_COMMAND}"
        )
    cases = load_checker_set()
    groups = groups_by_passage(cases)

    started_at = time.perf_counter()
    results = []
    async with Client(server_url, timeout=CALL_TIMEOUT_SECONDS) as mcp_client:
        offered_tools = {tool.name for tool in await mcp_client.list_tools()}
        assert BATCH_TOOL_NAME in offered_tools, (
            f"the running server has no {BATCH_TOOL_NAME} tool: restart citation-checker-mcp "
            "so it serves the new code"
        )
        for group in groups:
            call_result = await mcp_client.call_tool(
                BATCH_TOOL_NAME,
                {
                    "claims": [case["claim"] for case in group],
                    "source_text": group[0]["source_text"],
                },
            )
            checked = CheckedClaims.model_validate(call_result.structured_content)
            results.extend(zip(group, checked.checks, strict=True))
    elapsed_seconds = time.perf_counter() - started_at

    exact_by_verdict: Counter = Counter()
    pass_fail_by_verdict: Counter = Counter()
    total_by_verdict: Counter = Counter(case["expected_verdict"] for case in cases)
    wrongly_approved = []
    group_sizes = ", ".join(str(len(group)) for group in groups)
    print(f"\n{len(cases)} claims in {len(groups)} calls ({group_sizes}), {elapsed_seconds:.1f} s")
    for case, claim_check in results:
        expected = case["expected_verdict"]
        should_pass = expected == PASSING_VERDICT
        did_pass = claim_check.verdict == PASSING_VERDICT
        exact_by_verdict[expected] += claim_check.verdict == expected
        pass_fail_by_verdict[expected] += should_pass == did_pass
        if not should_pass and did_pass:
            wrongly_approved.append(case["id"])
        if claim_check.verdict != expected:
            print(
                f"  {case['id']} ({case['trap']}): expected {expected}, got "
                f"{claim_check.verdict}: {claim_check.reason}"
            )

    exact_total = sum(exact_by_verdict.values())
    pass_fail_total = sum(pass_fail_by_verdict.values())
    print(f"exact verdict:  {exact_total} of {len(cases)} (single checks: {BASELINE_EXACT})")
    print(f"pass or fail:   {pass_fail_total} of {len(cases)} (single checks: {len(cases)})")
    for verdict, total in sorted(total_by_verdict.items()):
        print(
            f"  expected {verdict}: exact {exact_by_verdict[verdict]} of {total}, "
            f"pass or fail {pass_fail_by_verdict[verdict]} of {total}"
        )
    print(f"wrongly approved (expected to fail, came back supported): {wrongly_approved or 'none'}")

    gate_met = (
        exact_total >= GATE_EXACT_AT_LEAST
        and pass_fail_total == len(cases)
        and not wrongly_approved
    )
    print(
        f"D-81 gate (exact >= {GATE_EXACT_AT_LEAST}, pass or fail {len(cases)} of {len(cases)}, "
        f"none wrongly approved): {'ADOPT' if gate_met else 'DO NOT ADOPT'}"
    )

    assert not wrongly_approved, f"claims that must fail were approved: {wrongly_approved}"
