"""route_after_critic: back to the writer, or on.

CONCEPT: conditional-routing (D-87 to D-89). A conditional edge reads state
and picks what comes next. The critic decides each round whether the revise
loop goes on, with every fact the decision needs (the cap, whether the last
round made progress, the run's budget), and writes that decision to
loop_stop_reason: empty while failed claims go back to the writer, a reason
once the loop has ended. This router only reads it (D-87), so the loop's
rules live in one place.

It returns a decision, not a node name (D-88): supervisor.py maps "revise"
to the writer and "done" to the end of the run, and in Phase 6 maps "done" to
human_approval without this function or its tests changing.

A router is not a node, so it lives here rather than in graph/nodes/ (D-89).
"""

from collections.abc import Mapping
from typing import Any, Literal

# The two critic decisions, used as the keys of the conditional edge's path_map.
REVISE = "revise"
DONE = "done"

# The two human-approval decisions, used as the keys of the conditional edge's path_map.
APPROVED = "approved"
REJECTED = "rejected"

CriticRoute = Literal["revise", "done"]
ApprovalRoute = Literal["approved", "rejected"]


def route_after_critic(state: Mapping[str, Any]) -> CriticRoute:
    """'revise' while the critic leaves the loop open, 'done' once it gives a reason to stop."""
    if state.get("loop_stop_reason"):
        return DONE
    return REVISE


def route_after_approval(state: Mapping[str, Any]) -> ApprovalRoute:
    """'approved' once the human approves, 'rejected' when sent back with feedback."""
    approval = state.get("approval")
    if approval is not None and approval.decision == APPROVED:
        return APPROVED
    return REJECTED
