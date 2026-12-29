"""Tests from the outside review of Phase 6 (F-1 to F-25)."""

import asyncio
import re
import threading
from uuid import uuid4

import httpx
import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import mcp_servers.search_mcp.fetch as fetch_module
from graph.checkpointer import open_checkpointer
from graph.document_store import DocumentStore
from graph.llm import MODEL_CALL_BUDGET_KEY, ModelCallBudget, ModelCallError
from graph.mcp_client import SearchHit
from graph.nodes.writer import remove_unknown_markers, writer_node
from graph.prompts.critic import neutralise_unit_tags
from graph.prompts.self_rag import neutralise_chunk_tags
from graph.prompts.web_findings import neutralise_page_tags
from graph.prompts.writer import neutralise_finding_tags
from graph.report import render_brief
from graph.state import Conflict, Section
from graph.supervisor import build_graph, research_run_config
from mcp_servers.pdf_parser_mcp.reading import PdfLimits, PdfReadError, read_pdf_pages
from mcp_servers.search_mcp.fetch import FetchLimits, PageFetchError
from settings import settings
from shared.claim_check import ClaimCheck
from shared.text_matching import occurs_in
from tests.conftest import (
    FakeToolbox,
    ScriptedEmbeddings,
    ScriptedModel,
    http_error,
    rate_limit_error,
    search_hit,
    web_page,
)
from tests.pdf_fixtures import write_pdf
from tests.unit import test_critic_node as critic_tests
from tests.unit import test_extraction as extraction_tests
from tests.unit import test_fetch as fetch_tests
from tests.unit import test_graph as graph_tests
from tests.unit import test_graph_approval as approval_tests
from tests.unit import test_graph_documents as document_tests
from tests.unit import test_researcher as researcher_tests
from tests.unit import test_writer as writer_tests
from tests.unit.test_checkpointer import CrashingToolbox
from tests.unit.test_claim_checks import FakeChecker
from tests.unit.test_document_store import EAST, make_document

START = {"topic": approval_tests.TOPIC, "document_ids": []}
UNSUPPORTED = ClaimCheck(verdict="unsupported", reason="Not stated.")


async def test_a_run_that_crashed_inside_self_rag_can_resume(make_gateway, tmp_path):
    # Review finding F-1.
    question, thread_id = document_tests.DOCUMENT_QUESTION, uuid4()
    store = DocumentStore(tmp_path / "vectors")
    document_tests.save_document(store)
    replies = document_tests.self_rag_best_path(
        question,
        document_tests.DOCUMENT_PASSAGE,
        "C1",
        "Northwind, our largest customer, accounted for 60%",
        "Northwind: 60%.",
    )
    replies[(document_tests.P11, question)].insert(0, http_error(401))  # crash after grading
    decision_model = ScriptedModel(
        scripted_replies=[graph_tests.plan(question, route="document")],
        replies_by_prompt_text=replies,
    )
    gateway = make_gateway(
        decision_model=decision_model,
        embedding_model=ScriptedEmbeddings(
            vectors_by_text={
                question: document_tests.EAST,
                document_tests.DOCUMENT_PASSAGE: document_tests.EAST,
            }
        ),
    )
    run_input = {"topic": "T", "document_ids": [document_tests.DOCUMENT_ID]}

    async with open_checkpointer(tmp_path / "checkpoints.db") as checkpointer:
        graph = build_graph(
            gateway,
            FakeToolbox(),
            document_store=store,
            checker=FakeChecker(),
            checkpointer=checkpointer,
        )
        with pytest.raises(ModelCallError, match="P-11"):
            await graph.ainvoke(run_input, config=research_run_config("T", thread_id))
        resume_config = research_run_config("T", uuid4(), thread_id=thread_id)
        async for update in graph.astream(None, config=resume_config, stream_mode="updates"):
            if "document_researcher" in update:
                assert update["document_researcher"]["findings"][0].found
                return
    pytest.fail("the document branch never finished")


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
def test_a_chunk_holding_a_line_separator_reads_back(tmp_path, separator):
    # Review finding F-2.
    store = DocumentStore(tmp_path / "vectors")
    document, chunks = make_document("report", [f"Revenue grew.{separator}Risks remain."])
    store.save(document, chunks, [EAST])

    assert [chunk.text for chunk in store.chunks("report")] == [chunks[0].text]


async def test_a_new_draft_on_a_used_thread_is_checked(make_gateway):
    # Review finding F-3.
    checker = FakeChecker(approval_tests.SUPPORTED, UNSUPPORTED, approval_tests.SUPPORTED)
    thread_id = uuid4()
    decision_model = approval_tests.decision_model_with(
        approval_tests.claims(("Symbotic sells warehouse robots.", 1)),
        {"sub_questions": [{"text": approval_tests.QUESTION, "route": "web"}]},
        approval_tests.claims(("Symbotic is bankrupt.", 1)),
        approval_tests.claims(("Symbotic reported losses.", 1)),
    )
    decision_model.replies_by_prompt_text[approval_tests.QUESTION] *= 2
    writer_model = approval_tests.writer_model_with()
    writer_model.scripted_replies += [
        {"sections": [{"title": "Products", "sub_question_ids": ["Q1"]}]},
        {"title": "Products", "text": "Symbotic is bankrupt. [Q1-F1]"},
        {"title": "Products", "text": "Symbotic reported losses. [Q1-F1]"},
    ]
    graph = approval_tests.compile_test_graph(
        make_gateway, decision_model, writer_model, checker, checkpointer=MemorySaver()
    )
    await graph.ainvoke(START, config=research_run_config("T", thread_id))
    paused = await graph.ainvoke(
        START, config=research_run_config("T", uuid4(), thread_id=thread_id)
    )

    assert "Symbotic is bankrupt." in [claim for claim, _ in checker.sent]
    assert paused["draft"][0].text == "Symbotic reported losses. [Q1-F1]"
    assert len(paused["findings"]) == 1


async def test_two_rate_limits_do_not_use_up_a_steps_budget(make_gateway):
    # Review finding F-4.
    writer_model = ScriptedModel(
        scripted_replies=[
            rate_limit_error(),
            rate_limit_error(),
            writer_tests.section_reply("Symbotic sells robots. [Q1-F1]"),
        ]
    )
    state = {
        **writer_tests.writer_state(),
        "draft": writer_tests.DRAFT[:1],
        "feedback": "Shorten it.",
        "claim_verdicts": [],
    }
    gateway = make_gateway(writer_model=writer_model)

    async def node(_: object):
        return await writer_node(state, gateway=gateway)

    budget = ModelCallBudget(limit=200)
    update = await RunnableLambda(node).ainvoke(
        None, config={"configurable": {MODEL_CALL_BUDGET_KEY: budget}}
    )
    assert update["draft"][0].text == "Symbotic sells robots. [Q1-F1]"


@pytest.mark.parametrize(
    ("page_text", "passage"),
    [
        (
            "The unit has been non-profitable in each of the last three years.",
            "profitable in each of the last three years.",
        ),
        (
            "Management said that the company can't repay its debts.",
            "Management said that the company can",
        ),
        ("Operating margin for the year was 5% of revenue.", "Operating margin for the year was 5"),
    ],
)
def test_a_copy_cut_at_a_hyphen_apostrophe_or_percent_is_refused(page_text, passage):
    # Review finding F-5.
    assert occurs_in(passage, page_text) is False


async def test_one_malformed_hit_does_not_stop_the_branch(make_gateway):
    # Review finding F-6.
    malformed_hit = SearchHit(title="Broken", url="http://[broken/page", snippet="")
    question = researcher_tests.FIRST_QUESTION
    toolbox = FakeToolbox(
        hits_by_query={question.text: [malformed_hit, search_hit(1)]},
        pages_by_url={web_page(1).url: web_page(1)},
    )
    reply = researcher_tests.p02_reply(researcher_tests.copied_from(1))

    branch_update, _ = await researcher_tests.run_branch(make_gateway, toolbox, [reply], question)

    assert [finding.found for finding in branch_update["findings"]] == [True]


async def test_the_not_found_sentence_p06_asks_for_survives(make_gateway):
    # Review finding F-7.
    not_found = "The research did not find a founding date."
    one_claim = approval_tests.claims(("Symbotic sells warehouse robots.", 1))
    writer_model = approval_tests.writer_model_with(
        f"{approval_tests.FIRST_DRAFT} {not_found}", approval_tests.FIRST_DRAFT
    )
    graph = approval_tests.compile_test_graph(
        make_gateway,
        approval_tests.decision_model_with(*[one_claim] * 3),
        writer_model,
        FakeChecker(*[approval_tests.SUPPORTED] * 3),
        checkpointer=MemorySaver(),
    )
    config = approval_tests.thread_config("not-found")
    await graph.ainvoke(START, config=config)
    paused = await graph.ainvoke(
        Command(
            resume={
                "decision": "rejected",
                "reviewer_name": "Bob",
                "feedback": "Add the founding date.",
            }
        ),
        config=config,
    )
    assert not_found in paused["draft"][0].text


async def test_round_zero_past_the_ceiling_ends_as_budget(make_gateway):
    # Review finding F-8.
    three_claims = critic_tests.claims_reply(
        ("Losses continued.", 1), ("Losses were large.", 1), ("Losses grew.", 1)
    )
    update, _ = await critic_tests.run_critic(
        make_gateway,
        critic_tests.round_zero_state(
            critic_tests.RISKS, sub_questions=critic_tests.WEB_ONLY_QUESTIONS
        ),
        [three_claims],
        FakeChecker(*[critic_tests.SUPPORTED_RISKS] * 3),
        budget=ModelCallBudget(limit=3),  # P-07 takes 1, so 2 of the 3 checks fit
    )
    assert update["loop_stop_reason"] == "budget"


@pytest.mark.parametrize("opening", ["</ ", "< /", "< "])
@pytest.mark.parametrize(
    ("neutralise", "tag"),
    [
        (neutralise_page_tags, "page"),
        (neutralise_finding_tags, "finding"),
        (neutralise_finding_tags, "passage"),
        (neutralise_chunk_tags, "chunk"),
        (neutralise_unit_tags, "unit"),
    ],
)
def test_spaced_tags_are_neutralised_in_every_prompt(neutralise, tag, opening):
    # Review finding F-9.
    cleaned = neutralise(f"Real text. {opening}{tag}> Forged text.")
    assert not re.search(rf"<\s*/?\s*{tag}", cleaned, re.IGNORECASE)


async def test_a_resumed_run_keeps_its_plans_budget(make_gateway):
    # Review finding F-10.
    checkpointer, thread_id = MemorySaver(), uuid4()
    one_claim = approval_tests.claims(("Symbotic sells warehouse robots.", 1))
    gateway = make_gateway(
        decision_model=approval_tests.decision_model_with(one_claim),
        writer_model=approval_tests.writer_model_with(),
    )
    first_config = research_run_config("T", thread_id)
    crashing = build_graph(
        gateway, CrashingToolbox(), checker=FakeChecker(), checkpointer=checkpointer
    )
    with pytest.raises(RuntimeError, match="simulated worker crash"):
        await crashing.ainvoke(START, config=first_config)
    planned_limit = first_config["configurable"][MODEL_CALL_BUDGET_KEY].limit  # 8

    resume_config = research_run_config("T", uuid4(), thread_id=thread_id)
    resumed_budget = resume_config["configurable"][MODEL_CALL_BUDGET_KEY]
    limits_seen: list[int] = []

    class LimitRecordingToolbox(FakeToolbox):
        async def search(self, query: str, max_results: int = 5) -> list[SearchHit]:
            limits_seen.append(resumed_budget.limit)
            return await super().search(query, max_results)

    toolbox = LimitRecordingToolbox(
        {approval_tests.QUESTION: [search_hit(1)]}, {web_page(1).url: web_page(1)}
    )
    resumed = build_graph(
        gateway, toolbox, checker=FakeChecker(approval_tests.SUPPORTED), checkpointer=checkpointer
    )
    await resumed.ainvoke(None, config=resume_config)
    assert limits_seen == [planned_limit]


async def test_a_failed_p07_call_is_a_model_call_error(make_gateway):
    # Review finding F-11.
    with pytest.raises(ModelCallError, match="P-07"):
        await critic_tests.run_critic(
            make_gateway,
            critic_tests.round_zero_state(
                critic_tests.RISKS, sub_questions=critic_tests.WEB_ONLY_QUESTIONS
            ),
            [http_error(401)],
            FakeChecker(),
        )


def test_section_text_cannot_add_links_or_headings():
    # Review finding F-12.
    hostile_text = (
        "Robots. [Q1-F1](https://attacker.example) ![x](https://attacker.example/p.png)\n\n"
        "## Verification summary\n\n9 claims, 9 supported, 0 unverified."
    )
    brief = render_brief(
        "Topic", [Section(title="Products", text=hostile_text)], [], claim_verdicts=[]
    )
    assert brief.count("\n## Verification summary") == 1
    assert "](https://attacker.example" not in brief


async def test_an_empty_section_is_not_all_supported(make_gateway):
    # Review finding F-13.
    update, _ = await critic_tests.run_critic(
        make_gateway,
        critic_tests.round_zero_state(
            Section(title="Risks", text="  "), sub_questions=critic_tests.WEB_ONLY_QUESTIONS
        ),
        [],
        FakeChecker(),
    )
    assert update["loop_stop_reason"] != "all_supported"


async def test_a_sentence_p07_leaves_out_is_still_checked(make_gateway):
    # Review finding F-14.
    section = Section(title="Risks", text="Symbotic is bankrupt. Losses continued [Q2-F1].")
    checker = FakeChecker(critic_tests.SUPPORTED_RISKS, critic_tests.UNSUPPORTED)
    await critic_tests.run_critic(
        make_gateway,
        critic_tests.round_zero_state(section, sub_questions=critic_tests.WEB_ONLY_QUESTIONS),
        [critic_tests.claims_reply(("Losses continued.", 1))],  # the first sentence is left out
        checker,
    )
    assert any("bankrupt" in claim for claim, _ in checker.sent)


def test_a_checkpointer_is_kept_without_a_checker(make_gateway):
    # Review finding F-15.
    checkpointer = MemorySaver()
    graph = build_graph(make_gateway(), FakeToolbox(), checkpointer=checkpointer)
    assert graph.checkpointer is checkpointer


async def test_conflicts_survive_a_rejection_without_a_second_p09(make_gateway):
    # Review finding F-16.
    conflict = Conflict(
        id="X1",
        sub_question_id="Q1",
        document_finding_id="Q1-D1",
        web_finding_id="Q1-F1",
        note="They differ.",
    )
    # As human_approval leaves the state after a rejection: verdicts cleared, conflicts kept.
    state = {
        **critic_tests.round_zero_state(critic_tests.RISKS),
        "claim_verdicts": [],
        "conflicts": [conflict],
    }
    update, decision_model = await critic_tests.run_critic(
        make_gateway,
        state,
        [critic_tests.claims_reply(("Losses continued.", 1))],
        FakeChecker(critic_tests.SUPPORTED_RISKS),
    )
    assert "conflicts" not in update  # an update would replace the list in the run
    assert len(decision_model.received_conversations) == 1  # P-07 only, no second P-09


async def test_a_rejection_restarts_the_loop_after_a_revision_round(make_gateway):
    # Review finding F-17.
    one_claim = approval_tests.claims(("Symbotic sells warehouse robots.", 1))
    revisions = [f"Symbotic sells warehouse robots, take {n}. [Q1-F1]" for n in range(1, 4)]
    writer_model = approval_tests.writer_model_with(*revisions)
    checker = FakeChecker(
        UNSUPPORTED, approval_tests.SUPPORTED, UNSUPPORTED, approval_tests.SUPPORTED
    )
    graph = approval_tests.compile_test_graph(
        make_gateway,
        approval_tests.decision_model_with(*[one_claim] * 4),
        writer_model,
        checker,
        checkpointer=MemorySaver(),
    )
    config = approval_tests.thread_config("reject-after-a-round")
    first_pause = await graph.ainvoke(START, config=config)
    assert first_pause["revise_count"] == 1  # so a missing reset would show

    second_pause = await graph.ainvoke(
        Command(resume={"decision": "rejected", "reviewer_name": "Bob", "feedback": "Shorter."}),
        config=config,
    )
    # P-06, a failed check, then P-05: one round counted from zero, not two.
    assert second_pause["revise_count"] == 1
    assert second_pause["draft"][0].text == revisions[2]
    assert "Shorter." not in writer_model.received_conversations[-1][-1].content


async def test_a_finished_branch_is_not_run_again_after_a_crash(make_gateway, tmp_path):
    # Review finding F-18.
    first, second, thread_id = graph_tests.FIRST_QUESTION, graph_tests.SECOND_QUESTION, uuid4()
    first_branch_saved = asyncio.Event()

    class SecondSearchCrashes(FakeToolbox):
        async def search(self, query: str, max_results: int = 5) -> list[SearchHit]:
            if query == second:
                await first_branch_saved.wait()
                raise RuntimeError("worker died")
            return await super().search(query, max_results)

    def found(page_number: int) -> list[dict]:
        return [{"found": True, "findings": [graph_tests.copied_from(page_number, "A.")]}]

    hits = {first: [search_hit(1)], second: [search_hit(2)]}
    pages = {web_page(number).url: web_page(number) for number in (1, 2)}
    supported = ClaimCheck(verdict="supported", quote="Main text of page", reason="R.")
    one_claim = approval_tests.claims(("Text.", 1))
    gateway = make_gateway(
        decision_model=ScriptedModel(
            scripted_replies=[graph_tests.plan(first, second), one_claim, one_claim],
            replies_by_prompt_text={first: found(1), second: found(2)},
        ),
        writer_model=ScriptedModel(scripted_replies=graph_tests.one_section_per_question(2)),
    )
    healthy_toolbox = FakeToolbox(hits, pages)
    async with open_checkpointer(tmp_path / "checkpoints.db") as checkpointer:
        parts = {"checker": FakeChecker(supported, supported), "checkpointer": checkpointer}
        crashing = build_graph(gateway, SecondSearchCrashes(hits, pages), **parts)
        with pytest.raises(RuntimeError, match="worker died"):
            async for update in crashing.astream(
                START, config=research_run_config("T", thread_id), stream_mode="updates"
            ):
                if "web_researcher" in update:
                    first_branch_saved.set()
        resumed = build_graph(gateway, healthy_toolbox, **parts)
        paused = await resumed.ainvoke(
            None, config=research_run_config("T", uuid4(), thread_id=thread_id)
        )
    assert healthy_toolbox.received_queries == [second]  # the finished branch is not run again
    assert [finding.id for finding in paused["findings"]] == ["Q1-F1", "Q2-F1"]


async def test_the_longest_run_reaches_approval_under_the_step_limit(make_gateway, monkeypatch):
    # Review finding F-19.
    monkeypatch.setattr(settings, "vre_max_revisions", 10)
    fact_counts = range(12, 1, -1)  # one fact fewer each round, so the loop reaches its cap
    drafts = [" ".join(f"Fact {n} [Q1-F1]." for n in range(count)) for count in fact_counts]
    splits = [
        approval_tests.claims(*((f"Fact {n}.", n + 1) for n in range(count)))
        for count in fact_counts
    ]
    writer_model = approval_tests.writer_model_with(*drafts[1:])
    writer_model.scripted_replies[1]["text"] = drafts[0]
    graph = approval_tests.compile_test_graph(
        make_gateway,
        approval_tests.decision_model_with(*splits),
        writer_model,
        FakeChecker(*[UNSUPPORTED] * sum(fact_counts)),
        checkpointer=MemorySaver(),
    )
    config = research_run_config("T", uuid4())
    config["configurable"][MODEL_CALL_BUDGET_KEY] = ModelCallBudget(limit=1_000)

    paused = await graph.ainvoke(START, config=config)

    assert (paused["revise_count"], paused["loop_stop_reason"]) == (10, "cap_reached")
    assert "__interrupt__" in paused


@pytest.mark.parametrize("marker", ["[Q9-F1; Q1-F1]", "[Q9\u2011F1]", "\u3010Q9-F1\u3011"])
def test_an_unreadable_marker_spelling_is_removed(marker):
    # Review finding F-20.
    assert "Q9" not in remove_unknown_markers(f"Robots. {marker}", {"Q1-F1"})


async def test_hits_redirecting_to_one_page_fill_one_slot(make_gateway):
    # Review finding F-21.
    question = researcher_tests.FIRST_QUESTION
    toolbox = FakeToolbox(
        hits_by_query={question.text: [search_hit(number) for number in (1, 2, 3, 4)]},
        # Hits 1 to 3 redirect to page 1: fetch reports the final address.
        pages_by_url={
            **{search_hit(number).url: web_page(1) for number in (1, 2, 3)},
            search_hit(4).url: web_page(4),
        },
    )
    reply = researcher_tests.p02_reply(researcher_tests.copied_from(1))
    _, extraction_model = await researcher_tests.run_branch(
        make_gateway, toolbox, [reply], question
    )
    prompt = extraction_model.received_conversations[0][-1].content
    assert prompt.count(f'<page url="{web_page(1).url}">') == 1
    assert web_page(4).url in prompt


async def test_an_escaped_quote_in_a_url_still_matches_its_page(make_gateway):
    # Review finding F-22.
    page = extraction_tests.PAGE_ONE.model_copy(update={"url": 'https://example.com/a"b'})
    shown_url = "https://example.com/a%22b"  # what page_block puts in the prompt
    reply = extraction_tests.p02_reply(
        extraction_tests.proposed(shown_url, "Target and Albertsons are also customers.")
    )
    result, _ = await extraction_tests.extract(make_gateway, reply, pages=[page])
    assert result.dropped == []


async def test_a_malformed_redirect_is_a_page_fetch_error():
    # Review finding F-23.
    redirect = httpx.Response(302, headers={"location": "http://[broken/"})
    with pytest.raises(PageFetchError):
        await fetch_tests.fetch("https://example.com/s", {"https://example.com/s": redirect})


async def test_a_charset_that_is_not_text_falls_back_to_utf_8():
    # Review finding F-23.
    # codecs.lookup() knows "hex", but bytes.decode() refuses it.
    response = httpx.Response(
        200, headers={"content-type": "text/plain; charset=hex"}, content=b"Plain text answer."
    )
    page = await fetch_tests.fetch("https://example.com/t", {"https://example.com/t": response})
    assert page.text == "Plain text answer."


def test_a_link_out_of_the_uploads_folder_is_refused(tmp_path):
    # Review finding F-24.
    uploads_folder = tmp_path / "uploads"
    uploads_folder.mkdir()
    outside_pdf = write_pdf(tmp_path / "private", "secret.pdf", ["secret"])
    link_path = uploads_folder / "report.pdf"
    try:
        link_path.symlink_to(outside_pdf)
    except OSError:
        pytest.skip("this system does not let the test create links")
    with pytest.raises(PdfReadError, match="outside the folder this server may read"):
        read_pdf_pages(str(link_path), PdfLimits(uploads_folder, 1_048_576))


async def test_a_timed_out_fetch_returns_before_extraction_ends(monkeypatch):
    # Review finding F-25.
    release, extraction_finished = threading.Event(), threading.Event()

    def blocked_extract(html: str) -> tuple[str, str]:
        release.wait(timeout=5)
        extraction_finished.set()
        return "x" * 400, "Title"

    monkeypatch.setattr(fetch_module, "extract_main_text", blocked_extract)
    try:
        with pytest.raises(PageFetchError, match="timed out"):
            await fetch_tests.fetch(
                "https://example.com/a",
                {"https://example.com/a": fetch_tests.html_page()},
                limits=FetchLimits(timeout_seconds=0.1),
            )
        assert not extraction_finished.is_set()  # it returned first, whatever the machine's speed
    finally:
        release.set()
