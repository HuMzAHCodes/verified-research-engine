"""A run's request budget, sized to its plan (D-58).

CONCEPT: subgraph-wrapper, choice C. The budget (D-43) stops a run that has
gone wrong, a loop past its designed cap, before it spends the account. A
fixed 30 fitted a Phase 3 brief; a document sub-question alone can cost 13
requests, so one number would either stop a legitimate document plan or be
too loose to guard a small web plan. After the planner, the run's budget is
set to what its plan can cost at worst:

    chat calls = planner 1
               + 1 per web branch (P-02)
               + SELF_RAG_WORST_CHAT_CALLS per document branch
               + writer 1 (outline) + 1 per sub-question (sections)
    budget     = chat calls x 2 (one schema retry each, rule G-8)

never above the budget the run started with, which is VRE_MAX_MODEL_CALLS_PER_RUN
(the ceiling). A Phase 3 plan of six web sub-questions gives 28, close to
D-43's 30; the largest plan (six sub-questions, all `both`) gives 160.

CONCEPT: local-embeddings, decision 3 (D-69). Embeddings no longer count: the
model runs on this machine, costs nothing, and spends no vendor's quota, so
the budget, which caps what a run can spend, has nothing to cap there. Until
then each document branch added its Self-RAG embeddings (2).

Transport retries also spend the budget (D-43) and have no reserve beyond
the doubling; the live run measures how close a real run comes.

CONCEPT: capped-revise-loop, decision 3 (D-79). The plan's budget has no room
for the critic, whose cost depends on a draft that does not exist when the
planner sizes it. So the critic refits the budget at each of its steps: the
limit becomes what has been sent plus that step's worst case, never above
the ceiling the run started with. A bug that loops inside a step still hits
that step's limit; the ceiling still bounds the whole run. Before a revision
round, revision_round_fits says whether the round's worst case fits under
the ceiling; if not, the critic ends the loop ("budget") instead of failing
the run. The worst cases, each chat call doubled for its schema retry:

    round 0, before splitting   (sections with cited units x P-07
                                 + sub-questions with both kinds of finding x P-09) x 2
    the checks                  1 per claim
    a revision round            failed sections x (P-05 + P-07) x 2
                                + those sections' claims in the last round

A check is one request to citation-checker-mcp, not through the gateway, so
nothing counts it on its own: the critic calls spend_check_request once per
check. The server's own retries are not seen here (D-79).
"""

import logging

from graph.llm import TRANSPORT_ATTEMPTS, current_call_budget
from graph.nodes.document_researcher import DOCUMENT_ROUTES
from graph.nodes.researcher import WEB_ROUTES
from graph.self_rag.state import MAX_REVISIONS, MAX_SEARCH_PASSES
from graph.state import SubQuestion

logger = logging.getLogger(__name__)

# Self-RAG's worst path, from its own caps: every pass makes P-15, P-10, P-11,
# P-12, and P-14, and the one revision adds P-13. Each pass also embeds once,
# locally, which the budget does not count (D-69).
CHAT_CALLS_PER_SELF_RAG_PASS = 5
SELF_RAG_WORST_CHAT_CALLS = MAX_SEARCH_PASSES * CHAT_CALLS_PER_SELF_RAG_PASS + MAX_REVISIONS
# Each chat call may need its one schema retry (G-8).
REQUESTS_PER_CHAT_CALL = 2


def planned_request_budget(sub_questions: list[SubQuestion]) -> int:
    """The most requests this plan can need, every designed cap reached."""
    web_branches = sum(1 for question in sub_questions if question.route in WEB_ROUTES)
    document_branches = sum(1 for question in sub_questions if question.route in DOCUMENT_ROUTES)
    chat_calls = (
        1  # the planner
        + web_branches
        + document_branches * SELF_RAG_WORST_CHAT_CALLS
        + 1  # the writer's outline
        + len(sub_questions)  # at most one section per sub-question
    )
    return chat_calls * REQUESTS_PER_CHAT_CALL


def critic_round_zero_requests(sections_with_units: int, conflict_questions: int) -> int:
    """The most requests round 0's model calls can need: P-07 per section, P-09 per question."""
    return (sections_with_units + conflict_questions) * REQUESTS_PER_CHAT_CALL


def critic_check_requests(claim_count: int) -> int:
    """The requests the checks of a round spend: one per claim (D-79)."""
    return claim_count


def revision_round_requests(failed_sections: int, last_round_claims: int) -> int:
    """The most requests one revision round can need.

    For each failed section, P-05 rewrites it and P-07 splits it again, each
    with its schema retry; then each of its claims is checked once, counted
    from the last round, since P-05 may remove claims but may not add any.
    """
    rewrite_and_split_calls = failed_sections * 2  # P-05 and P-07
    return rewrite_and_split_calls * REQUESTS_PER_CHAT_CALL + critic_check_requests(
        last_round_claims
    )


def feedback_revision_requests(section_count: int) -> int:
    """The most requests one human-feedback revision pass can need: P-06 per section,
    allowing schema and transport retries up to the run ceiling (D-98, F-4)."""
    return section_count * REQUESTS_PER_CHAT_CALL * TRANSPORT_ATTEMPTS


def fit_budget_to_step(worst_requests: int, step_name: str) -> int | None:
    """Set the limit to what has been sent plus this step's worst case, never above the ceiling.

    Unlike fit_budget_to_plan, this may raise the limit: critic and post-approval
    feedback steps are not in the initial plan (D-79, D-98). Outside a run
    there is no budget: None.
    """
    budget = current_call_budget()
    if budget is None:
        return None
    budget.limit = min(budget.ceiling, budget.requests_sent + worst_requests)
    logger.info(
        "run budget: %d requests for %s (%d already sent, step worst case %d, ceiling %d)",
        budget.limit,
        step_name,
        budget.requests_sent,
        worst_requests,
        budget.ceiling,
    )
    return budget.limit


def fit_budget_to_critic_step(worst_requests: int, step_name: str) -> int | None:
    """Backwards-compatible alias for critic steps."""
    return fit_budget_to_step(worst_requests, step_name)


def revision_round_fits(worst_requests: int) -> bool:
    """True if one more revision round can be afforded under the ceiling (D-79).

    Outside a run there is no budget, so any round fits.
    """
    budget = current_call_budget()
    if budget is None:
        return True
    return budget.requests_sent + worst_requests <= budget.ceiling


def spend_check_request() -> None:
    """Count one check against the run's budget, or stop the run if it is used up."""
    budget = current_call_budget()
    if budget is not None:
        budget.spend("P-08")


def fit_budget_to_plan(sub_questions: list[SubQuestion]) -> int | None:
    """Lower the run's budget to what its plan can need; never raise it.

    Called by the planner once the plan is checked. The budget lives in the
    run's config (D-43), so every branch sees the new limit. Outside a run
    (a node test, a live check of the planner) there is no budget: None.
    """
    budget = current_call_budget()
    if budget is None:
        return None
    planned_budget = planned_request_budget(sub_questions)
    budget.limit = min(budget.limit, planned_budget)
    logger.info(
        "run budget: %d requests for this plan (planned %d; %d already sent)",
        budget.limit,
        planned_budget,
        budget.requests_sent,
    )
    return budget.limit
