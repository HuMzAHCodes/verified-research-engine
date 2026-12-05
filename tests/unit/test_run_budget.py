"""Tests of the run budget sized to the plan (D-58) and refitted by the critic (D-79).

CONCEPT: subgraph-wrapper, choice C. The formula is checked against the two
plans it was agreed on, and the sizing against the run's budget object.

CONCEPT: capped-revise-loop, decision 3. The critic's worst cases are checked
against hand-worked numbers, and its refits against the ceiling: raised past
the plan, never past VRE_MAX_MODEL_CALLS_PER_RUN.
"""

import pytest
from langchain_core.runnables import RunnableLambda

from graph.llm import MODEL_CALL_BUDGET_KEY, ModelCallBudget, ModelCallBudgetExceeded
from graph.run_budget import (
    SELF_RAG_WORST_CHAT_CALLS,
    critic_check_requests,
    critic_round_zero_requests,
    fit_budget_to_critic_step,
    fit_budget_to_plan,
    planned_request_budget,
    revision_round_fits,
    revision_round_requests,
    spend_check_request,
)
from graph.state import SubQuestion


def plan_of(*routes: str) -> list[SubQuestion]:
    return [
        SubQuestion(id=f"Q{n}", text=f"Question {n}?", route=route)
        for n, route in enumerate(routes, start=1)
    ]


def test_self_rags_worst_path_follows_its_caps():
    # Two passes of P-15, P-10, P-11, P-12, P-14, plus the one revision (P-13).
    assert SELF_RAG_WORST_CHAT_CALLS == 11


def test_a_phase_3_plan_of_six_web_questions_gives_28():
    # (1 + 6 + 1 + 6) x 2: close to D-43's fixed 30.
    assert planned_request_budget(plan_of(*["web"] * 6)) == 28


def test_the_largest_plan_gives_160_under_the_ceiling_of_200():
    # (1 + 6 + 6 x 11 + 1 + 6) x 2. Local embeddings are not counted (D-69);
    # with Mistral's they added 6 x 2, for 172.
    assert planned_request_budget(plan_of(*["both"] * 6)) == 160


def test_a_document_question_costs_more_than_a_web_one():
    assert planned_request_budget(plan_of("document")) == (1 + 11 + 1 + 1) * 2 == 28
    assert planned_request_budget(plan_of("web")) == (1 + 1 + 1 + 1) * 2 == 8


async def in_a_run(budget: ModelCallBudget, sub_questions: list[SubQuestion]):
    async def size(_: object):
        return fit_budget_to_plan(sub_questions)

    return await RunnableLambda(size).ainvoke(
        None, config={"configurable": {MODEL_CALL_BUDGET_KEY: budget}}
    )


async def test_the_budget_is_lowered_to_the_plan():
    budget = ModelCallBudget(limit=200)

    assert await in_a_run(budget, plan_of("web", "web")) == 12
    assert budget.limit == 12


async def test_the_budget_is_never_raised_above_where_the_run_started():
    # A ceiling set low (VRE_MAX_MODEL_CALLS_PER_RUN, or a test) still holds.
    budget = ModelCallBudget(limit=10)

    assert await in_a_run(budget, plan_of(*["both"] * 6)) == 10


def test_outside_a_run_there_is_no_budget_to_size():
    assert fit_budget_to_plan(plan_of("web")) is None


# ---------------------------------------------------------------------------
# CONCEPT: capped-revise-loop, decision 3 (D-79): the critic's refits.
# ---------------------------------------------------------------------------


async def run_with(budget: ModelCallBudget, step):
    """Run step() inside a run whose config carries budget, as a node would."""

    async def call(_: object):
        return step()

    return await RunnableLambda(call).ainvoke(
        None, config={"configurable": {MODEL_CALL_BUDGET_KEY: budget}}
    )


def test_round_zero_doubles_each_p07_and_p09_call():
    # Six sections and four sub-questions with both kinds of finding.
    assert critic_round_zero_requests(sections_with_units=6, conflict_questions=4) == 20


def test_each_check_is_one_request():
    assert critic_check_requests(30) == 30


def test_a_revision_round_rewrites_splits_and_checks_the_failed_sections():
    # Two failed sections: (2 x P-05 + 2 x P-07) x 2, plus their 9 claims.
    assert revision_round_requests(failed_sections=2, last_round_claims=9) == 8 + 9


def test_the_budget_starts_with_its_ceiling_and_keeps_it():
    budget = ModelCallBudget(limit=200)
    budget.limit = 28  # lowered to a plan

    assert budget.ceiling == 200


async def test_the_critic_raises_the_budget_above_the_plan():
    budget = ModelCallBudget(limit=200)
    await in_a_run(budget, plan_of("web", "web"))  # lowered to 12
    budget.requests_sent = 12

    new_limit = await run_with(budget, lambda: fit_budget_to_critic_step(20, "round 0"))

    assert new_limit == budget.limit == 32


async def test_the_critic_never_raises_the_budget_above_the_ceiling():
    budget = ModelCallBudget(limit=200)
    await in_a_run(budget, plan_of(*["both"] * 6))  # lowered to 160
    budget.requests_sent = 150

    new_limit = await run_with(budget, lambda: fit_budget_to_critic_step(80, "the checks"))

    assert new_limit == 200


async def test_a_step_that_overspends_its_own_worst_case_is_stopped():
    budget = ModelCallBudget(limit=200)
    budget.requests_sent = 50
    await run_with(budget, lambda: fit_budget_to_critic_step(2, "one section's P-07"))

    def spend_three():
        for _ in range(3):
            spend_check_request()

    with pytest.raises(ModelCallBudgetExceeded):
        await run_with(budget, spend_three)
    assert budget.requests_sent == 52


async def test_a_revision_round_fits_only_under_the_ceiling():
    budget = ModelCallBudget(limit=200)
    budget.requests_sent = 180

    assert await run_with(budget, lambda: revision_round_fits(20)) is True
    assert await run_with(budget, lambda: revision_round_fits(21)) is False


async def test_each_check_spends_one_request():
    budget = ModelCallBudget(limit=200)

    await run_with(budget, spend_check_request)

    assert budget.requests_sent == 1


def test_outside_a_run_the_critics_budget_helpers_do_nothing():
    assert fit_budget_to_critic_step(10, "round 0") is None
    assert revision_round_fits(10_000) is True
    spend_check_request()  # no budget, no error
