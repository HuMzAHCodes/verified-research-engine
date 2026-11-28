"""Live check of citation-checker-mcp on the checker set (TC-MCP-03).

CONCEPT: claim-verification, decision 7 (D-76). Runs only on request
(`uv run pytest -m live`), never in CI. Needs citation-checker-mcp running
(scripts/start_mcp_servers.ps1); skipped, with the start command, if it is
not. One check per case of evals/checker_set.jsonl: about 26 requests to
gemini-3.1-flash-lite. The limiter allows one every 5 s, but each check took
about 15 s in the first run (388 s for 26), so the model's reply time sets
the pace: about six and a half minutes.

It prints what "What we measured" needs: agreement on the exact verdict and
on pass or fail (only "supported" passes), per expected verdict; the cases
the checker got wrong, with its reason; requests and time. It asserts only
what must never happen: a case that must fail coming back "supported". That
is the checker's most damaging error (a wrong claim approved); a correct
claim failed costs a revision, not a wrong brief.
"""

import time
from collections import Counter

import pytest

from graph.citation_checker_client import START_SERVER_COMMAND, CitationCheckerClient
from settings import settings
from shared.claim_check import PASSING_VERDICT
from tests.live.test_mcp_client_live import server_is_listening
from tests.unit.test_checker_set import load_checker_set

pytestmark = pytest.mark.live


async def test_the_checker_on_the_checker_set():
    if not server_is_listening(settings.vre_citation_checker_mcp_url):
        pytest.skip(
            f"citation-checker-mcp is not running at {settings.vre_citation_checker_mcp_url}; "
            f"start it with: {START_SERVER_COMMAND}"
        )
    cases = load_checker_set()

    started_at = time.perf_counter()
    results = []
    async with CitationCheckerClient.connect(settings.vre_citation_checker_mcp_url) as checker:
        for case in cases:
            claim_check = await checker.check_claim(case["claim"], case["source_text"])
            results.append((case, claim_check))
    elapsed_seconds = time.perf_counter() - started_at

    exact_by_verdict: Counter = Counter()
    pass_fail_by_verdict: Counter = Counter()
    total_by_verdict: Counter = Counter(case["expected_verdict"] for case in cases)
    wrongly_approved = []
    print(f"\n{len(cases)} checks in {elapsed_seconds:.1f} s")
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
    print(f"exact verdict:  {exact_total} of {len(cases)}")
    print(f"pass or fail:   {pass_fail_total} of {len(cases)}")
    for verdict, total in sorted(total_by_verdict.items()):
        print(
            f"  expected {verdict}: exact {exact_by_verdict[verdict]} of {total}, "
            f"pass or fail {pass_fail_by_verdict[verdict]} of {total}"
        )
    print(f"wrongly approved (expected to fail, came back supported): {wrongly_approved or 'none'}")

    assert not wrongly_approved, f"claims that must fail were approved: {wrongly_approved}"
