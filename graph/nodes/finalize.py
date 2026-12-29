"""The finalize node: render the approved brief into final_report.

CONCEPT: interrupt-and-resume, decision 4 (D-99). Runs only after human
approval. Reuses render_brief() so the verified Markdown brief (sections,
conflicting evidence, cited sources, unverified labels, verification summary)
is stored once in state.final_report. Phase 7 hooks preference saving here.
"""

from collections.abc import Mapping
from typing import Any

from graph.report import render_brief


def finalize_node(state: Mapping[str, Any]) -> dict[str, str]:
    """Render the approved draft and verification results into final_report."""
    final_report = render_brief(
        topic=state["topic"],
        draft=state["draft"],
        findings=state.get("findings", []),
        claim_verdicts=state.get("claim_verdicts"),
        conflicts=state.get("conflicts"),
        revise_count=state.get("revise_count", 0),
        loop_stop_reason=state.get("loop_stop_reason", ""),
    )
    return {"final_report": final_report}
