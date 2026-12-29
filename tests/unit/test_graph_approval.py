"""Whole-graph approval gate tests with MemorySaver (D-96 to D-100).

CONCEPT: interrupt-and-resume. Compiles the full research graph via
build_graph with an in-memory checkpointer, pauses at human_approval,
inspects the interrupt payload, resumes via Command(resume=...) with both
approved and rejected decisions, and verifies final_report creation
(TC-APR-01, TC-APR-03, TC-APR-04, TC-APR-05, TC-APR-08, TC-WRT-05).
"""

import logging
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from graph.prompts.writer import FEEDBACK_SYSTEM
from graph.report import render_brief
from graph.state import Approval
from graph.supervisor import build_graph, research_run_config
from settings import settings
from shared.claim_check import ClaimCheck
from tests.conftest import FakeToolbox, ScriptedModel, search_hit, web_page
from tests.unit.test_claim_checks import FakeChecker

TOPIC = "Due diligence on Symbotic"
QUESTION = "What does Symbotic sell?"
SUPPORTED = ClaimCheck(verdict="supported", quote="Main text of page 1", reason="Stated.")
FIRST_DRAFT = "Symbotic sells warehouse robots. [Q1-F1]"
FEEDBACK_REVISED_DRAFT = "Symbotic sells automated warehouse robots to retailers. [Q1-F1]"


@pytest.fixture(autouse=True)
def graph_settings_as_designed(monkeypatch):
    monkeypatch.setattr(settings, "vre_max_model_calls_per_run", 200)
    monkeypatch.setattr(settings, "vre_max_revisions", 3)
    monkeypatch.setattr(settings, "vre_critic_concurrency", 3)


def decision_model_with(*critic_replies: dict) -> ScriptedModel:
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
    return ScriptedModel(
        scripted_replies=[
            {"sections": [{"title": "Products", "sub_question_ids": ["Q1"]}]},
            {"title": "Products", "text": FIRST_DRAFT},
            *({"title": "Products", "text": revision} for revision in revisions),
        ]
    )


def claims(*texts_and_units: tuple[str, int]) -> dict:
    return {"claims": [{"text": text, "unit_number": unit} for text, unit in texts_and_units]}


def thread_config(thread_id: str) -> dict:
    run_config = research_run_config(TOPIC, uuid4())
    return {
        **run_config,
        "configurable": {**run_config["configurable"], "thread_id": thread_id},
    }


def compile_test_graph(
    make_gateway,
    decision_model: ScriptedModel,
    writer_model: ScriptedModel,
    checker: FakeChecker,
    *,
    checkpointer: MemorySaver | None,
):
    return build_graph(
        make_gateway(decision_model=decision_model, writer_model=writer_model),
        FakeToolbox(
            hits_by_query={QUESTION: [search_hit(1)]},
            pages_by_url={web_page(1).url: web_page(1)},
        ),
        checker=checker,
        checkpointer=checkpointer,
    )


async def test_graph_pauses_at_human_approval_and_finalizes_on_approve(make_gateway):
    # TC-APR-01, TC-APR-03, TC-APR-05.
    graph = compile_test_graph(
        make_gateway,
        decision_model_with(claims(("Symbotic sells warehouse robots.", 1))),
        writer_model_with(),
        FakeChecker(SUPPORTED),
        checkpointer=MemorySaver(),
    )
    config = thread_config("thread-approve")

    paused = await graph.ainvoke({"topic": TOPIC, "document_ids": []}, config=config)

    assert "__interrupt__" in paused
    assert len(paused["__interrupt__"]) == 1
    payload = paused["__interrupt__"][0].value
    assert payload["draft"][0].text == FIRST_DRAFT
    assert len(payload["claim_verdicts"]) == 1
    assert payload["conflicts"] == []
    assert "final_report" not in paused
    assert (await graph.aget_state(config)).next == ("human_approval",)

    final_state = await graph.ainvoke(
        Command(resume={"decision": "approved", "reviewer_name": "Alice"}),
        config=config,
    )

    assert "__interrupt__" not in final_state
    assert final_state["approval"] == Approval(decision="approved", reviewer_name="Alice")
    assert final_state["feedback"] == ""
    assert final_state["final_report"] == render_brief(
        TOPIC,
        final_state["draft"],
        final_state["findings"],
        claim_verdicts=final_state["claim_verdicts"],
        conflicts=final_state["conflicts"],
        revise_count=final_state["revise_count"],
        loop_stop_reason=final_state["loop_stop_reason"],
    )
    assert (await graph.aget_state(config)).next == ()


async def test_reject_with_feedback_runs_p06_resets_critic_loop_and_pauses_again(make_gateway):
    # TC-APR-04, TC-WRT-05, D-96, D-98, D-99.
    writer_model = writer_model_with(FEEDBACK_REVISED_DRAFT)
    graph = compile_test_graph(
        make_gateway,
        decision_model_with(
            claims(("Symbotic sells warehouse robots.", 1)),
            claims(("Symbotic sells automated warehouse robots to retailers.", 1)),
        ),
        writer_model,
        FakeChecker(SUPPORTED, SUPPORTED),
        checkpointer=MemorySaver(),
    )
    config = thread_config("thread-reject")

    first_pause = await graph.ainvoke({"topic": TOPIC, "document_ids": []}, config=config)
    assert first_pause["__interrupt__"][0].value["draft"][0].text == FIRST_DRAFT

    second_pause = await graph.ainvoke(
        Command(
            resume={
                "decision": "rejected",
                "reviewer_name": "Bob",
                "feedback": "Mention retailers and automation.",
            }
        ),
        config=config,
    )

    assert "__interrupt__" in second_pause
    assert second_pause["approval"] == Approval(decision="rejected", reviewer_name="Bob")
    assert second_pause["feedback"] == ""
    assert second_pause["revise_count"] == 0
    assert second_pause["__interrupt__"][0].value["draft"][0].text == FEEDBACK_REVISED_DRAFT

    # Writer ran outline, initial section, then P-06 feedback revision.
    feedback_system, feedback_human = writer_model.received_conversations[2]
    assert feedback_system.content == FEEDBACK_SYSTEM
    assert "Mention retailers and automation." in feedback_human.content

    final_state = await graph.ainvoke(
        Command(resume={"decision": "approved", "reviewer_name": "Alice"}),
        config=config,
    )
    assert FEEDBACK_REVISED_DRAFT in final_state["final_report"]
    assert final_state["approval"] == Approval(decision="approved", reviewer_name="Alice")


async def test_reject_without_feedback_fails_validation_and_stays_paused(make_gateway):
    # TC-APR-08: invalid resume input does not advance past human_approval.
    graph = compile_test_graph(
        make_gateway,
        decision_model_with(claims(("Symbotic sells warehouse robots.", 1))),
        writer_model_with(),
        FakeChecker(SUPPORTED),
        checkpointer=MemorySaver(),
    )
    config = thread_config("thread-invalid")

    await graph.ainvoke({"topic": TOPIC, "document_ids": []}, config=config)

    with pytest.raises(ValidationError):
        await graph.ainvoke(
            Command(resume={"decision": "rejected", "reviewer_name": "Bob", "feedback": "   "}),
            config=config,
        )

    assert (await graph.aget_state(config)).next == ("human_approval",)

    final_state = await graph.ainvoke(
        Command(resume={"decision": "approved", "reviewer_name": "Alice"}),
        config=config,
    )
    assert "final_report" in final_state


async def test_without_checkpointer_graph_skips_approval_and_logs_warning(make_gateway, caplog):
    # D-100: callers without a checkpointer finish at the critic as in Phase 5.
    with caplog.at_level(logging.WARNING):
        graph = compile_test_graph(
            make_gateway,
            decision_model_with(claims(("Symbotic sells warehouse robots.", 1))),
            writer_model_with(),
            FakeChecker(SUPPORTED),
            checkpointer=None,
        )
        final_state = await graph.ainvoke({"topic": TOPIC, "document_ids": []})

    assert "no checkpointer given" in caplog.text
    assert "__interrupt__" not in final_state
    assert "approval" not in final_state
    assert "final_report" not in final_state
