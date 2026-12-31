"""The revise loop through the whole graph, with no network (D-87 to D-91).

CONCEPT: conditional-routing. build_graph is called as in production, with
a checker, but around scripted models, FakeToolbox, and the fake checker. A
topic goes in and the final state comes out, so the loop can be followed
end to end: the writer's first draft, the critic's round, the edge back to
the writer, the revision of the failed section only, the critic's next
round, and the end of the run (TC-VER-05, TC-WRT-04); a checker that fails
everything stops the loop (TC-VER-06) with the claims labelled in the brief
(TC-VER-07). Without a checker the graph is the Phase 4 graph (D-90).

One web sub-question, so the run has one section and the scripted replies
come in a fixed order; P-02's reply is keyed to the question's text, as in
test_graph.py.
"""

import logging
from uuid import uuid4

import pytest

from graph.report import render_brief
from graph.supervisor import (
    FIRST_DRAFT_STEPS,
    LANGGRAPH_DEFAULT_RECURSION_LIMIT,
    STEPS_PER_REVISION_ROUND,
    build_graph,
    research_run_config,
    run_recursion_limit,
)
from settings import settings
from shared.claim_check import ClaimCheck
from tests.conftest import FakeToolbox, ScriptedModel, search_hit, web_page
from tests.unit.test_claim_checks import FakeChecker

TOPIC = "Due diligence on Symbotic"
QUESTION = "What does Symbotic sell?"
SUPPORTED = ClaimCheck(verdict="supported", quote="Main text of page 1", reason="Stated.")
UNSUPPORTED = ClaimCheck(verdict="unsupported", quote="", reason="The passage does not say so.")
FIRST_DRAFT = "Symbotic sells robots [Q1-F1]. It holds 90% of the market [Q1-F1]."


@pytest.fixture(autouse=True)
def graph_settings_as_designed(monkeypatch):
    # Outside test review F-16: keep developer .env overrides from changing unit test counts.
    monkeypatch.setattr(settings, "vre_max_model_calls_per_run", 200)
    monkeypatch.setattr(settings, "vre_max_revisions", 3)
    monkeypatch.setattr(settings, "vre_critic_concurrency", 3)


def decision_model_with(*critic_replies: dict) -> ScriptedModel:
    """The planner's reply, P-02's reply for the one question, then the critic's P-07 replies."""
    page = web_page(1)
    return ScriptedModel(
        scripted_replies=[
            {"sub_questions": [{"text": QUESTION, "route": "web"}]},
            *critic_replies,
        ],
        replies_by_prompt_text={
            QUESTION: [
                {
                    "found": True,
                    "findings": [
                        {
                            "url": page.url,
                            "passage": page.text.split(". ")[0] + ".",
                            "answer": "Warehouse robots.",
                        }
                    ],
                }
            ]
        },
    )


def writer_model_with(*revisions: str) -> ScriptedModel:
    """The outline, the first draft of the one section, then each P-05 revision."""
    return ScriptedModel(
        scripted_replies=[
            {"sections": [{"title": "Products", "sub_question_ids": ["Q1"]}]},
            {"title": "Products", "text": FIRST_DRAFT},
            *({"title": "Products", "text": revision} for revision in revisions),
        ]
    )


def claims(*texts_and_units: tuple[str, int]) -> dict:
    return {"claims": [{"text": text, "unit_number": unit} for text, unit in texts_and_units]}


async def run_loop(make_gateway, decision_model, writer_model, checker) -> dict:
    graph = build_graph(
        make_gateway(decision_model=decision_model, writer_model=writer_model),
        FakeToolbox(
            hits_by_query={QUESTION: [search_hit(1)]},
            pages_by_url={web_page(1).url: web_page(1)},
        ),
        checker=checker,
    )
    return await graph.ainvoke(
        {"topic": TOPIC, "document_ids": []}, config=research_run_config(TOPIC, uuid4())
    )


async def test_a_failed_claim_goes_back_and_the_revised_section_passes(make_gateway):
    decision_model = decision_model_with(
        claims(("Symbotic sells robots.", 1), ("Symbotic holds 90% of the market.", 2)),
        claims(("Symbotic sells robots.", 1)),
    )
    writer_model = writer_model_with("Symbotic sells robots [Q1-F1].")
    checker = FakeChecker(SUPPORTED, UNSUPPORTED, SUPPORTED)

    final_state = await run_loop(make_gateway, decision_model, writer_model, checker)

    # TC-VER-05: the failed claim went back; one revision, then the loop ended.
    assert final_state["revise_count"] == 1
    assert final_state["loop_stop_reason"] == "all_supported"
    assert final_state["draft"][0].text == "Symbotic sells robots [Q1-F1]."
    assert [verdict.verdict for verdict in final_state["claim_verdicts"]] == ["supported"]
    assert not any(verdict.unverified for verdict in final_state["claim_verdicts"])
    # Outline, first draft, one P-05; two checks in round 0, one in round 1.
    assert len(writer_model.received_conversations) == 3
    assert len(checker.sent) == 3
    # TC-WRT-04: the revision prompt held the failed claim, not the passed one.
    revision_prompt = writer_model.received_conversations[2][-1].content
    assert "C2 (unsupported): Symbotic holds 90% of the market." in revision_prompt
    assert "C1 (" not in revision_prompt
    # Every scripted reply was used: no extra call, no missing one.
    assert decision_model.scripted_replies == writer_model.scripted_replies == []


async def test_a_checker_that_fails_everything_stops_the_loop_with_claims_labelled(make_gateway):
    decision_model = decision_model_with(
        claims(("Symbotic sells robots.", 1), ("Symbotic holds 90% of the market.", 2)),
        claims(("Symbotic sells warehouse robots.", 1), ("Symbotic leads the market.", 2)),
    )
    writer_model = writer_model_with(
        "Symbotic sells warehouse robots [Q1-F1]. It leads the market [Q1-F1]."
    )
    checker = FakeChecker(UNSUPPORTED, UNSUPPORTED, UNSUPPORTED, UNSUPPORTED)

    final_state = await run_loop(make_gateway, decision_model, writer_model, checker)

    # TC-VER-06: the second round fixed nothing, so the loop stopped there.
    assert final_state["loop_stop_reason"] == "no_progress"
    assert final_state["revise_count"] == 1
    assert len(checker.sent) == 4
    # TC-VER-07: both claims stay in the brief, labelled, and the brief ends
    # with the summary.
    assert all(verdict.unverified for verdict in final_state["claim_verdicts"])
    brief = render_brief(
        TOPIC,
        final_state["draft"],
        final_state["findings"],
        claim_verdicts=final_state["claim_verdicts"],
        conflicts=final_state["conflicts"],
        revise_count=final_state["revise_count"],
        loop_stop_reason=final_state["loop_stop_reason"],
    )
    assert "**[unverified: C1]**" in brief and "**[unverified: C2]**" in brief
    assert brief.rstrip().splitlines()[-1].startswith("- **C2**")


async def test_the_cap_is_respected_through_the_graph(make_gateway, monkeypatch):
    # With no revision rounds allowed, round 0's failure ends the run at once.
    monkeypatch.setattr(settings, "vre_max_revisions", 0)
    decision_model = decision_model_with(claims(("Symbotic sells robots.", 1)))
    writer_model = writer_model_with()
    first_draft = "Symbotic sells robots [Q1-F1]."
    writer_model.scripted_replies[1] = {"title": "Products", "text": first_draft}

    final_state = await run_loop(
        make_gateway, decision_model, writer_model, FakeChecker(UNSUPPORTED)
    )

    assert (final_state["loop_stop_reason"], final_state["revise_count"]) == ("cap_reached", 0)
    assert len(writer_model.received_conversations) == 2  # no P-05
    assert final_state["claim_verdicts"][0].unverified


async def test_without_a_checker_the_run_ends_at_the_writer(make_gateway, caplog):
    decision_model = decision_model_with()
    writer_model = writer_model_with()

    with caplog.at_level(logging.WARNING):
        final_state = await run_loop(make_gateway, decision_model, writer_model, checker=None)

    assert final_state["draft"][0].text == FIRST_DRAFT
    assert "claim_verdicts" not in final_state
    assert "no citation checker given" in caplog.text


def test_the_step_limit_is_never_below_langgraphs_default():
    assert run_recursion_limit(3) == LANGGRAPH_DEFAULT_RECURSION_LIMIT


def test_the_step_limit_grows_with_the_cap():
    # 6 steps for a first draft, 2 per round, a margin of 3.
    assert run_recursion_limit(10) == 29


def test_each_run_is_given_the_step_limit(monkeypatch):
    monkeypatch.setattr(settings, "vre_max_revisions", 10)

    run_config = research_run_config(TOPIC, uuid4())

    assert run_config["recursion_limit"] == 29


@pytest.mark.parametrize("max_revisions", [0, 3, 10])
def test_a_legitimate_run_always_fits_under_the_step_limit(max_revisions):
    steps_needed = FIRST_DRAFT_STEPS + STEPS_PER_REVISION_ROUND * max_revisions
    assert steps_needed < run_recursion_limit(max_revisions)


async def test_each_round_costs_the_steps_the_limit_assumes(make_gateway):
    # Outside test review F-10: verify the step formula against a real graph run.
    graph = build_graph(
        make_gateway(
            decision_model=decision_model_with(
                claims(("Symbotic sells robots.", 1), ("Symbotic holds 90% of the market.", 2)),
                claims(("Symbotic sells robots.", 1)),
            ),
            writer_model=writer_model_with("Symbotic sells robots [Q1-F1]."),
        ),
        FakeToolbox(
            hits_by_query={QUESTION: [search_hit(1)]},
            pages_by_url={web_page(1).url: web_page(1)},
        ),
        checker=FakeChecker(SUPPORTED, UNSUPPORTED, SUPPORTED),
    )

    steps = [
        update
        async for update in graph.astream(
            {"topic": TOPIC, "document_ids": []},
            config=research_run_config(TOPIC, uuid4()),
            stream_mode="updates",
        )
    ]

    assert len(steps) == FIRST_DRAFT_STEPS + STEPS_PER_REVISION_ROUND * 1
