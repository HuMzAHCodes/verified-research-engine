"""SQLite checkpointing and recovery tests across restarts (D-101 to D-103).

CONCEPT: checkpointing-and-recovery. Tests real AsyncSqliteSaver persistence
across separate open_checkpointer sessions and newly compiled graphs:
- WAL mode, parent folder creation, and settings.checkpoint_db_path default
- TC-JOB-07: simulated crash mid-research, restart from checkpoint without
  re-running planner
- TC-APR-06: restart while paused at human_approval, verifying full Pydantic
  RunState round-trip across reject -> P-06 -> critic -> approve -> finalize
- Checkpoint cleanup via adelete_thread
"""

from uuid import uuid4

import pytest
from langgraph.types import Command

from graph.checkpointer import open_checkpointer
from graph.report import render_brief
from graph.state import Approval, ClaimVerdict, Finding, Section, SubQuestion
from graph.supervisor import build_graph, research_run_config
from settings import settings
from shared.claim_check import ClaimCheck
from tests.conftest import FakeToolbox, ScriptedModel, search_hit, web_page
from tests.unit.test_claim_checks import FakeChecker

TOPIC = "Due diligence on Symbotic"
QUESTION = "What does Symbotic sell?"
SUPPORTED = ClaimCheck(verdict="supported", quote="Main text of page 1", reason="Stated.")
FIRST_DRAFT = "Symbotic sells warehouse robots. [Q1-F1]"
FEEDBACK_DRAFT = "Symbotic sells automated warehouse robots to retailers. [Q1-F1]"


@pytest.fixture(autouse=True)
def graph_settings_as_designed(monkeypatch):
    monkeypatch.setattr(settings, "vre_max_model_calls_per_run", 200)
    monkeypatch.setattr(settings, "vre_max_revisions", 3)
    monkeypatch.setattr(settings, "vre_critic_concurrency", 3)


def finding_reply() -> dict:
    page = web_page(1)
    return {
        "found": True,
        "findings": [
            {
                "url": page.url,
                "passage": page.text.split(". ")[0] + ".",
                "answer": "Warehouse robots.",
            }
        ],
    }


def claims(*texts_and_units: tuple[str, int]) -> dict:
    return {"claims": [{"text": text, "unit_number": unit} for text, unit in texts_and_units]}


class CrashingToolbox(FakeToolbox):
    """FakeToolbox whose search raises once to simulate a worker dying mid-research."""

    async def search(self, query: str, max_results: int = 5) -> list:
        raise RuntimeError(f"simulated worker crash during {query}")


async def test_open_checkpointer_creates_dir_enables_wal_and_uses_default_path(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "vre_data_dir", tmp_path)

    async with open_checkpointer() as checkpointer:
        cursor = await checkpointer.conn.execute("PRAGMA journal_mode;")
        (journal_mode,) = await cursor.fetchone()
        tables_cursor = await checkpointer.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints';"
        )
        table_row = await tables_cursor.fetchone()

    assert settings.checkpoint_db_path.exists()
    assert journal_mode.lower() == "wal"
    assert table_row == ("checkpoints",)


async def test_tc_job_07_restart_after_crash_during_research_skips_completed_planner(
    tmp_path, make_gateway
):
    db_path = tmp_path / "db" / "checkpoints.db"
    thread_id = uuid4()

    # Process 1: planner succeeds and checkpoints sub_questions; research crashes.
    process1_decision = ScriptedModel(
        scripted_replies=[{"sub_questions": [{"text": QUESTION, "route": "web"}]}]
    )
    async with open_checkpointer(db_path) as checkpointer:
        graph1 = build_graph(
            make_gateway(
                decision_model=process1_decision,
                writer_model=ScriptedModel(scripted_replies=[]),
            ),
            CrashingToolbox(),
            checker=FakeChecker(SUPPORTED),
            checkpointer=checkpointer,
        )
        with pytest.raises(RuntimeError, match="simulated worker crash"):
            await graph1.ainvoke(
                {"topic": TOPIC, "document_ids": []},
                config=research_run_config(TOPIC, thread_id),
            )

    assert len(process1_decision.received_conversations) == 1

    # Process 2: fresh checkpointer & graph inspect saved state and resume from research.
    process2_decision = ScriptedModel(
        scripted_replies=[claims(("Symbotic sells warehouse robots.", 1))],
        replies_by_prompt_text={QUESTION: [finding_reply()]},
    )
    process2_writer = ScriptedModel(
        scripted_replies=[
            {"sections": [{"title": "Products", "sub_question_ids": ["Q1"]}]},
            {"title": "Products", "text": FIRST_DRAFT},
        ]
    )
    async with open_checkpointer(db_path) as checkpointer:
        graph2 = build_graph(
            make_gateway(decision_model=process2_decision, writer_model=process2_writer),
            FakeToolbox(
                hits_by_query={QUESTION: [search_hit(1)]},
                pages_by_url={web_page(1).url: web_page(1)},
            ),
            checker=FakeChecker(SUPPORTED),
            checkpointer=checkpointer,
        )
        resume_config = research_run_config(TOPIC, uuid4(), thread_id=thread_id)
        saved_state = await graph2.aget_state(resume_config)
        assert saved_state.next == ("web_researcher",)
        assert len(saved_state.values["sub_questions"]) == 1
        assert isinstance(saved_state.values["sub_questions"][0], SubQuestion)

        paused = await graph2.ainvoke(None, config=resume_config)
        assert "__interrupt__" in paused
        # Only P-02 (question extraction) and P-07 (claim split) ran in Process 2; P-01 skipped.
        assert len(process2_decision.received_conversations) == 2

        final_state = await graph2.ainvoke(
            Command(resume={"decision": "approved", "reviewer_name": "Alice"}),
            config=research_run_config(TOPIC, uuid4(), thread_id=thread_id),
        )

    assert FIRST_DRAFT in final_state["final_report"]


async def test_tc_apr_06_restart_while_paused_preserves_state_across_reject_and_approve(
    tmp_path, make_gateway, caplog
):
    db_path = tmp_path / "checkpoints.db"
    thread_id = uuid4()

    # Process 1: runs up to human_approval and stops cleanly.
    decision1 = ScriptedModel(
        scripted_replies=[
            {"sub_questions": [{"text": QUESTION, "route": "web"}]},
            claims(("Symbotic sells warehouse robots.", 1)),
        ],
        replies_by_prompt_text={QUESTION: [finding_reply()]},
    )
    writer1 = ScriptedModel(
        scripted_replies=[
            {"sections": [{"title": "Products", "sub_question_ids": ["Q1"]}]},
            {"title": "Products", "text": FIRST_DRAFT},
        ]
    )
    toolbox = FakeToolbox(
        hits_by_query={QUESTION: [search_hit(1)]},
        pages_by_url={web_page(1).url: web_page(1)},
    )
    async with open_checkpointer(db_path) as checkpointer:
        graph1 = build_graph(
            make_gateway(decision_model=decision1, writer_model=writer1),
            toolbox,
            checker=FakeChecker(SUPPORTED),
            checkpointer=checkpointer,
        )
        first_pause = await graph1.ainvoke(
            {"topic": TOPIC, "document_ids": []},
            config=research_run_config(TOPIC, thread_id),
        )
        assert "__interrupt__" in first_pause

    # Process 2: fresh checkpointer loads paused state, verifies Pydantic models, and rejects.
    decision2 = ScriptedModel(
        scripted_replies=[claims(("Symbotic sells automated warehouse robots to retailers.", 1))]
    )
    writer2 = ScriptedModel(scripted_replies=[{"title": "Products", "text": FEEDBACK_DRAFT}])
    async with open_checkpointer(db_path) as checkpointer:
        graph2 = build_graph(
            make_gateway(decision_model=decision2, writer_model=writer2),
            toolbox,
            checker=FakeChecker(SUPPORTED),
            checkpointer=checkpointer,
        )
        config2 = research_run_config(TOPIC, uuid4(), thread_id=thread_id)
        snapshot = await graph2.aget_state(config2)
        assert snapshot.next == ("human_approval",)
        assert isinstance(snapshot.values["sub_questions"][0], SubQuestion)
        assert isinstance(snapshot.values["findings"][0], Finding)
        assert isinstance(snapshot.values["draft"][0], Section)
        assert isinstance(snapshot.values["claim_verdicts"][0], ClaimVerdict)

        second_pause = await graph2.ainvoke(
            Command(
                resume={
                    "decision": "rejected",
                    "reviewer_name": "Bob",
                    "feedback": "Mention retailers and automation.",
                }
            ),
            config=config2,
        )
        assert "__interrupt__" in second_pause
        assert second_pause["__interrupt__"][0].value["draft"][0].text == FEEDBACK_DRAFT

    # Process 3: fresh checkpointer approves, finalizes, and deletes the thread checkpoints.
    async with open_checkpointer(db_path) as checkpointer:
        graph3 = build_graph(
            make_gateway(
                decision_model=ScriptedModel(scripted_replies=[]),
                writer_model=ScriptedModel(scripted_replies=[]),
            ),
            toolbox,
            checker=FakeChecker(SUPPORTED),
            checkpointer=checkpointer,
        )
        config3 = research_run_config(TOPIC, uuid4(), thread_id=thread_id)
        final_state = await graph3.ainvoke(
            Command(resume={"decision": "approved", "reviewer_name": "Alice"}),
            config=config3,
        )

        assert final_state["approval"] == Approval(decision="approved", reviewer_name="Alice")
        assert final_state["final_report"] == render_brief(
            TOPIC,
            final_state["draft"],
            final_state["findings"],
            claim_verdicts=final_state["claim_verdicts"],
            conflicts=final_state["conflicts"],
            revise_count=final_state["revise_count"],
            loop_stop_reason=final_state["loop_stop_reason"],
        )

        await checkpointer.adelete_thread(str(thread_id))
        cleared = await graph3.aget_state(config3)
        assert cleared.values == {}

    assert "Deserializing unregistered type" not in caplog.text
