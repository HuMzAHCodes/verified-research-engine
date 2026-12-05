"""The critic's state models: ClaimVerdict and Conflict.

CONCEPT: capped-revise-loop (D-77, D-80, D-84, D-85). ClaimVerdict refuses
the contradictions no node may put into the run: a supported verdict without
its quote (FR-VER-03), a claim with no citation that is not unsupported
(FR-VER-04, TC-VER-04), and a supported claim labelled unverified
(FR-VER-07). The new run-state fields have no reducer, so the critic's list
replaces the last round's.
"""

from typing import get_type_hints

import pytest
from pydantic import ValidationError

from graph.state import ClaimVerdict, Conflict, RunState


def claim_verdict(**overrides) -> ClaimVerdict:
    fields = {
        "claim_id": "C1",
        "section": "Customers",
        "text": "Walmart is Symbotic's largest customer.",
        "finding_id": "Q1-D1",
        "verdict": "supported",
        "quote": "Walmart, our largest customer",
        "reason": "The passage names Walmart as the largest customer.",
    }
    return ClaimVerdict(**{**fields, **overrides})


def test_a_supported_claim_with_its_quote_passes():
    verdict = claim_verdict()

    assert verdict.passed
    assert not verdict.unverified


@pytest.mark.parametrize("verdict", ["partially_supported", "unsupported"])
def test_only_supported_passes(verdict):
    assert not claim_verdict(verdict=verdict, quote="").passed


@pytest.mark.parametrize("quote", ["", "   "])
def test_a_supported_verdict_without_a_quote_is_refused(quote):
    with pytest.raises(ValidationError, match="needs its quote"):
        claim_verdict(quote=quote)


def test_a_claim_with_no_citation_is_unsupported_and_kept_as_such():
    verdict = claim_verdict(finding_id=None, verdict="unsupported", quote="", reason="no citation")

    assert not verdict.passed


@pytest.mark.parametrize("verdict", ["supported", "partially_supported"])
def test_a_claim_with_no_citation_cannot_be_anything_but_unsupported(verdict):
    with pytest.raises(ValidationError, match="no finding must be unsupported"):
        claim_verdict(finding_id=None, verdict=verdict)


def test_a_failed_claim_can_be_labelled_unverified():
    verdict = claim_verdict(
        verdict="unsupported", quote="", reason="checker failed", unverified=True
    )

    assert verdict.unverified and not verdict.passed


def test_a_supported_claim_cannot_be_labelled_unverified():
    with pytest.raises(ValidationError, match="cannot be unverified"):
        claim_verdict(unverified=True)


def test_a_conflict_holds_both_findings_and_the_note():
    conflict = Conflict(
        id="X1",
        sub_question_id="Q2",
        document_finding_id="Q2-D1",
        web_finding_id="Q2-F3",
        note="The report gives 85% of revenue; the article gives 87%.",
    )

    assert (conflict.document_finding_id, conflict.web_finding_id) == ("Q2-D1", "Q2-F3")


def test_the_critics_run_state_fields_are_replaced_not_appended():
    # Only findings and search_failures carry a reducer (Annotated); the
    # critic's fields must be replaced each round (DATABASE_SCHEMA.md).
    hints = get_type_hints(RunState, include_extras=True)

    for field_name in ("claim_verdicts", "conflicts", "revise_count", "loop_stop_reason"):
        assert field_name in hints
        assert not hasattr(hints[field_name], "__metadata__"), field_name
