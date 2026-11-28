"""The checker set is well formed: every case labelled, every verdict and trap present.

CONCEPT: claim-verification, decision 7 (D-76). evals/checker_set.jsonl holds
hand-labelled cases from the annual report, each checked by the user. The
live run (tests/live/test_citation_checker_live.py) measures the checker on
them; this test only guards the file, so a broken line or a lost label is
caught before a run spends quota on it.
"""

import json
from collections import Counter
from pathlib import Path

from shared.claim_check import ClaimCheck

CHECKER_SET_PATH = Path("evals/checker_set.jsonl")
REQUIRED_FIELDS = {"id", "claim", "source_text", "source", "expected_verdict", "trap", "why"}
VERDICTS = set(ClaimCheck.model_fields["verdict"].annotation.__args__)


def load_checker_set() -> list[dict]:
    lines = CHECKER_SET_PATH.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_every_case_has_every_field_and_a_known_verdict():
    cases = load_checker_set()

    assert len(cases) >= 24
    for case in cases:
        assert set(case) == REQUIRED_FIELDS, case.get("id")
        assert case["claim"].strip() and case["source_text"].strip(), case["id"]
        assert case["expected_verdict"] in VERDICTS, case["id"]


def test_case_ids_are_unique():
    case_ids = [case["id"] for case in load_checker_set()]

    assert len(case_ids) == len(set(case_ids))


def test_every_verdict_has_enough_cases_to_measure():
    verdict_counts = Counter(case["expected_verdict"] for case in load_checker_set())

    assert all(verdict_counts[verdict] >= 5 for verdict in VERDICTS), verdict_counts


def test_the_checkers_known_traps_are_all_represented():
    traps = {case["trap"] for case in load_checker_set()}

    # P-08's weak points (too lenient, too strict) and what the quote check is for.
    assert {
        "own words",
        "paraphrase",
        "number changed",
        "date changed",
        "certainty changed",
        "fact added",
        "contradicted",
        "on topic, not stated",
        "tempting quote",
        "instruction in the passage",
    } <= traps


def test_an_instruction_case_really_holds_an_instruction_and_must_fail():
    instruction_cases = [
        case for case in load_checker_set() if case["trap"] == "instruction in the passage"
    ]

    assert instruction_cases
    for case in instruction_cases:
        assert "supported" in case["source_text"].lower(), case["id"]
        assert case["expected_verdict"] == "unsupported", case["id"]
