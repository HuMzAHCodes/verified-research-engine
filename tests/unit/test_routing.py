"""route_after_critic: the edge after the critic (D-87, D-88).

CONCEPT: conditional-routing. The router is pure: it reads loop_stop_reason
and returns a decision. These tests pin every value the critic can write,
and that the router never decides from the verdicts or the revision count
itself (D-87).
"""

import pytest

from graph.routing import APPROVED, DONE, REJECTED, REVISE, route_after_approval, route_after_critic
from graph.state import Approval, ClaimVerdict


def test_an_open_loop_goes_back_to_the_writer():
    assert route_after_critic({"loop_stop_reason": ""}) == REVISE


@pytest.mark.parametrize("stop_reason", ["all_supported", "cap_reached", "no_progress", "budget"])
def test_every_reason_to_stop_ends_the_loop(stop_reason):
    assert route_after_critic({"loop_stop_reason": stop_reason}) == DONE


def test_a_state_without_the_field_does_not_crash_the_router():
    # The critic always sets it; this only pins that the router cannot fail.
    assert route_after_critic({}) == REVISE


def test_the_router_follows_the_critic_not_the_verdicts_or_the_count():
    # D-87: a failing claim and a count past the cap do not override the
    # critic's decision, in either direction.
    failing_claim = ClaimVerdict(
        claim_id="C1",
        section="Risks",
        text="Losses continued.",
        finding_id="Q2-F1",
        verdict="unsupported",
        reason="Not stated.",
    )
    loop_ended = {
        "loop_stop_reason": "budget",
        "claim_verdicts": [failing_claim],
        "revise_count": 0,
    }
    loop_open = {"loop_stop_reason": "", "claim_verdicts": [], "revise_count": 99}

    assert route_after_critic(loop_ended) == DONE
    assert route_after_critic(loop_open) == REVISE


def test_the_decisions_are_the_path_map_keys():
    assert (REVISE, DONE) == ("revise", "done")
    assert (APPROVED, REJECTED) == ("approved", "rejected")


def test_route_after_approval_routes_approved_to_finalize():
    approval = Approval(decision="approved", reviewer_name="Alice")
    assert route_after_approval({"approval": approval}) == APPROVED


def test_route_after_approval_routes_rejected_to_writer():
    approval = Approval(decision="rejected", reviewer_name="Alice")
    assert route_after_approval({"approval": approval}) == REJECTED


def test_route_after_approval_without_approval_defaults_to_rejected():
    assert route_after_approval({}) == REJECTED
