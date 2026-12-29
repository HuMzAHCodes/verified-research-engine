"""The human approval gate: pause the run with interrupt() and validate the decision.

CONCEPT: interrupt-and-resume (D-13, D-14, D-96, D-98). LangGraph re-runs an
interrupted node from its start when resumed with Command(resume=...), so this
node performs no side effects before calling interrupt(). On resume, the
reviewer's decision is validated against ApprovalDecision:

- approved: records Approval and clears feedback.
- rejected: records Approval, stores feedback, resets revise_count to 0 (D-13),
  and clears loop_stop_reason and claim_verdicts so the feedback-revised draft
  receives a full critic check (conflicts stay intact).

Requirements: FR-APR-01 to FR-APR-05, FR-APR-07.
"""

from collections.abc import Mapping
from typing import Any, Literal

from langgraph.types import interrupt
from pydantic import BaseModel, model_validator

from graph.state import Approval

MAX_REVIEWER_NAME_CHARS = 100
MAX_FEEDBACK_CHARS = 4_000


class ApprovalDecision(BaseModel):
    """The reviewer's decision passed to Command(resume=...) (D-96, API_REFERENCE.md)."""

    decision: Literal["approved", "rejected"]
    reviewer_name: str
    feedback: str = ""

    @model_validator(mode="after")
    def validate_fields(self) -> "ApprovalDecision":
        self.reviewer_name = self.reviewer_name.strip()
        if not self.reviewer_name:
            raise ValueError("reviewer_name must not be blank")
        if len(self.reviewer_name) > MAX_REVIEWER_NAME_CHARS:
            raise ValueError(f"reviewer_name must be at most {MAX_REVIEWER_NAME_CHARS} characters")
        self.feedback = self.feedback.strip()
        if len(self.feedback) > MAX_FEEDBACK_CHARS:
            raise ValueError(f"feedback must be at most {MAX_FEEDBACK_CHARS} characters")
        if self.decision == "rejected" and not self.feedback:
            raise ValueError("feedback is required when rejecting a draft")
        return self


def human_approval_node(state: Mapping[str, Any]) -> dict[str, Any]:
    """Pause for human review and apply the validated decision to state."""
    payload = {
        "draft": state.get("draft", []),
        "claim_verdicts": state.get("claim_verdicts", []),
        "conflicts": state.get("conflicts", []),
    }
    raw_decision = interrupt(payload, response_schema=ApprovalDecision)
    decision = (
        raw_decision
        if isinstance(raw_decision, ApprovalDecision)
        else ApprovalDecision.model_validate(raw_decision)
    )
    approval = Approval(decision=decision.decision, reviewer_name=decision.reviewer_name)
    if decision.decision == "approved":
        return {"approval": approval, "feedback": ""}
    return {
        "approval": approval,
        "feedback": decision.feedback,
        "revise_count": 0,
        "loop_stop_reason": "",
        "claim_verdicts": [],
    }
