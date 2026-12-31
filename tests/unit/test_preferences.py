"""Tests for Phase 7 long-term preference memory (D-111 to D-115).

Covers:
- Preferences schema bounds and domain normalisation
- PreferenceStore on InMemoryStore and AsyncSqliteStore across restarts (TC-MEM-03)
- load_preferences_node and full-graph loading (TC-MEM-02)
- Mid-run preference updates leaving active runs isolated (TC-MEM-04)
- blocked_sources filtering (subdomains & redirects) and trusted_sources ordering (TC-RES-09)
- report_format flowing into planner P-01 and writer P-03 (TC-WRT-06)
"""

from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import ValidationError

from graph.checkpointer import open_checkpointer
from graph.mcp_client import SearchHit, WebPage
from graph.nodes.load_preferences import load_preferences_node
from graph.nodes.researcher import PAGES_PER_QUESTION, research_check_node, web_researcher_node
from graph.preferences import (
    DEFAULT_USER_KEY,
    PREFERENCES_NAMESPACE,
    PreferenceStore,
    open_preference_store,
)
from graph.state import MAX_REPORT_FORMAT_CHARS, Preferences, SubQuestion
from graph.supervisor import build_graph, research_run_config
from settings import settings
from shared.claim_check import ClaimCheck
from tests.conftest import FakeToolbox, ScriptedModel, search_hit, web_page
from tests.unit.test_claim_checks import FakeChecker

TOPIC = "Due diligence on Symbotic"
QUESTION = "What does Symbotic sell?"
SUPPORTED = ClaimCheck(verdict="supported", quote="Main text of page", reason="Stated.")


def page_for_url(url: str, title: str, text: str) -> WebPage:
    return WebPage(url=url, title=title, text=(text + " ") * 20, truncated=False)


class RecordingToolbox(FakeToolbox):
    """FakeToolbox recording every fetched URL in order."""

    def __init__(self, hits_by_query: dict[str, list[SearchHit]], pages_by_url: dict[str, WebPage]):
        super().__init__(hits_by_query=hits_by_query, pages_by_url=pages_by_url)
        self.fetched_urls: list[str] = []

    async def fetch(self, url: str) -> WebPage:
        self.fetched_urls.append(url)
        return await super().fetch(url)


def test_preferences_validation_and_domain_normalisation():
    prefs = Preferences(
        report_format="  Bullet summary first.  ",
        trusted_sources=["https://www.Reuters.com/markets", "sec.gov", "WWW.SEC.GOV.", "  "],
        blocked_sources=["http://Example-Content-Farm.com/a/b", "spam.org"],
    )

    assert prefs.report_format == "Bullet summary first."
    assert prefs.trusted_sources == ["reuters.com", "sec.gov"]
    assert prefs.blocked_sources == ["example-content-farm.com", "spam.org"]

    with pytest.raises(ValidationError, match="report_format"):
        Preferences(report_format="x" * (MAX_REPORT_FORMAT_CHARS + 1))


async def test_preference_store_defaults_and_save_round_trip():
    memory_store = InMemoryStore()
    pref_store = PreferenceStore(memory_store)

    assert await pref_store.load() == Preferences()

    saved = await pref_store.save(
        Preferences(
            report_format="Risks first.",
            trusted_sources=["sec.gov"],
            blocked_sources=["spam.example"],
        )
    )
    assert saved.updated_at.endswith("Z")
    assert await pref_store.load() == saved
    raw_item = await memory_store.aget(PREFERENCES_NAMESPACE, DEFAULT_USER_KEY)
    assert raw_item is not None and raw_item.value["report_format"] == "Risks first."


async def test_tc_mem_03_open_preference_store_persists_across_restarts(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vre_data_dir", tmp_path)

    async with open_preference_store() as store_1:
        cursor = await store_1.store.conn.execute("PRAGMA journal_mode;")
        (journal_mode,) = await cursor.fetchone()
        saved = await store_1.save(
            Preferences(
                report_format="Executive summary, then financials.",
                trusted_sources=["sec.gov", "reuters.com"],
                blocked_sources=["spam.example"],
            )
        )

    assert journal_mode.lower() == "wal"
    assert settings.store_db_path.exists()

    async with open_preference_store() as store_2:
        reloaded = await store_2.load()

    assert reloaded == saved


async def test_load_preferences_node_defaults_without_store_and_loads_with_store():
    default_update = await load_preferences_node({})
    assert default_update == {"preferences": Preferences()}

    pref_store = PreferenceStore(InMemoryStore())
    expected = await pref_store.save(Preferences(report_format="Concise bullets."))
    loaded_update = await load_preferences_node({}, preference_store=pref_store)
    assert loaded_update == {"preferences": expected}


async def test_tc_res_09_blocked_sources_dropped_before_fetch_and_redirects_blocked(make_gateway):
    question = SubQuestion(id="Q1", text=QUESTION, route="web")
    blocked_direct = SearchHit(title="Spam", url="https://www.content-farm.com/a", snippet="")
    blocked_sub = SearchHit(title="Sub", url="https://blog.content-farm.com/b", snippet="")
    redirect_to_blocked = SearchHit(title="Redir", url="https://safe.example/go", snippet="")
    allowed = SearchHit(title="Clean", url="https://trusted.example/page", snippet="")

    toolbox = RecordingToolbox(
        hits_by_query={QUESTION: [blocked_direct, blocked_sub, redirect_to_blocked, allowed]},
        pages_by_url={
            redirect_to_blocked.url: page_for_url(
                "https://content-farm.com/final", "Redirected Spam", "Blocked page text."
            ),
            allowed.url: page_for_url(
                allowed.url, "Trusted Page", "Symbotic sells warehouse automation systems."
            ),
        },
    )
    decision_model = ScriptedModel(
        scripted_replies=[
            {
                "found": True,
                "findings": [
                    {
                        "url": allowed.url,
                        "passage": "Symbotic sells warehouse automation systems.",
                        "answer": "Warehouse automation.",
                    }
                ],
            }
        ]
    )
    update = await web_researcher_node(
        {"sub_question": question, "blocked_sources": ["content-farm.com"]},
        gateway=make_gateway(decision_model=decision_model),
        toolbox=toolbox,
    )

    # Blocked search hits were never fetched; redirected blocked page never reached P-02.
    assert "https://www.content-farm.com/a" not in toolbox.fetched_urls
    assert "https://blog.content-farm.com/b" not in toolbox.fetched_urls
    p02_prompt = decision_model.received_conversations[0][-1].content
    assert "Blocked page text." not in p02_prompt
    assert allowed.url in p02_prompt
    assert "Symbotic sells warehouse automation systems." in p02_prompt
    assert [f.locator for f in update["findings"]] == [allowed.url]


async def test_all_hits_blocked_returns_no_evidence_without_search_failure(make_gateway):
    question = SubQuestion(id="Q1", text=QUESTION, route="web")
    toolbox = RecordingToolbox(
        hits_by_query={
            QUESTION: [SearchHit(title="Spam", url="https://spam.example/1", snippet="")]
        },
        pages_by_url={},
    )

    update = await web_researcher_node(
        {"sub_question": question, "blocked_sources": ["spam.example"]},
        gateway=make_gateway(decision_model=ScriptedModel(scripted_replies=[])),
        toolbox=toolbox,
    )

    assert toolbox.fetched_urls == []
    assert update["search_failures"] == []
    assert [f.found for f in update["findings"]] == [False]
    # research_check must not treat preference-filtered results as a dead search server.
    assert research_check_node({"sub_questions": [question], "search_failures": []}) == {}


async def test_trusted_sources_prioritised_ahead_of_other_results_within_page_cap(make_gateway):
    question = SubQuestion(id="Q1", text=QUESTION, route="web")
    hits = [
        SearchHit(title="Other 1", url="https://other1.example/a", snippet=""),
        SearchHit(title="Trusted 1", url="https://sec.gov/10k", snippet=""),
        SearchHit(title="Other 2", url="https://other2.example/b", snippet=""),
        SearchHit(title="Trusted 2", url="https://www.reuters.com/sym", snippet=""),
    ]
    pages = {
        hit.url: page_for_url(hit.url, hit.title, f"Text from {hit.title}.") for hit in hits
    }
    toolbox = RecordingToolbox(hits_by_query={QUESTION: hits}, pages_by_url=pages)
    decision_model = ScriptedModel(
        scripted_replies=[
            {
                "found": True,
                "findings": [
                    {
                        "url": "https://sec.gov/10k",
                        "passage": "Text from Trusted 1.",
                        "answer": "SEC.",
                    }
                ],
            }
        ]
    )

    await web_researcher_node(
        {"sub_question": question, "trusted_sources": ["sec.gov", "reuters.com"]},
        gateway=make_gateway(decision_model=decision_model),
        toolbox=toolbox,
    )

    p02_prompt = decision_model.received_conversations[0][-1].content
    assert PAGES_PER_QUESTION == 3
    assert "sec.gov" in p02_prompt
    assert "reuters.com" in p02_prompt
    assert "other1.example" in p02_prompt
    assert "other2.example" not in p02_prompt


async def test_tc_mem_02_tc_wrt_06_graph_loads_preferences_and_flows_report_format(
    tmp_path, make_gateway, caplog
):
    pref_db = tmp_path / "store" / "preferences.db"
    ckpt_db = tmp_path / "checkpoints.db"
    blocked_hit = SearchHit(title="Spam", url="https://blocked.example/post", snippet="")
    good_hit = search_hit(1)
    good_page = web_page(1)
    draft_text = "Symbotic sells warehouse robots. [Q1-F1]"

    decision_model = ScriptedModel(
        scripted_replies=[
            {"sub_questions": [{"text": QUESTION, "route": "web"}]},
            {"claims": [{"text": "Symbotic sells warehouse robots.", "unit_number": 1}]},
        ],
        replies_by_prompt_text={
            QUESTION: [
                {
                    "found": True,
                    "findings": [
                        {
                            "url": good_page.url,
                            "passage": good_page.text.split(". ")[0] + ".",
                            "answer": "Warehouse robots.",
                        }
                    ],
                }
            ]
        },
    )
    writer_model = ScriptedModel(
        scripted_replies=[
            {"sections": [{"title": "Executive Summary", "sub_question_ids": ["Q1"]}]},
            {"title": "Executive Summary", "text": draft_text},
        ]
    )
    toolbox = RecordingToolbox(
        hits_by_query={QUESTION: [blocked_hit, good_hit]},
        pages_by_url={good_page.url: good_page},
    )

    async with open_preference_store(pref_db) as pref_store_1:
        await pref_store_1.save(
            Preferences(
                report_format="Executive summary first, then bullet risks.",
                trusted_sources=["example.com"],
                blocked_sources=["blocked.example"],
            )
        )

    thread_id = uuid4()
    async with (
        open_preference_store(pref_db) as pref_store_2,
        open_checkpointer(ckpt_db) as checkpointer,
    ):
        graph = build_graph(
            make_gateway(decision_model=decision_model, writer_model=writer_model),
            toolbox,
            checker=FakeChecker(SUPPORTED),
            checkpointer=checkpointer,
            preference_store=pref_store_2,
        )
        paused = await graph.ainvoke(
            {"topic": TOPIC, "document_ids": []},
            config=research_run_config(TOPIC, thread_id),
        )
        assert paused["preferences"].report_format == "Executive summary first, then bullet risks."

        final_state = await graph.ainvoke(
            Command(resume={"decision": "approved", "reviewer_name": "Hassnain"}),
            config=research_run_config(TOPIC, uuid4(), thread_id=thread_id),
        )

    assert blocked_hit.url not in toolbox.fetched_urls
    planner_human = decision_model.received_conversations[0][-1].content
    outline_human = writer_model.received_conversations[0][-1].content
    assert "Preferred report format: Executive summary first, then bullet risks." in planner_human
    assert "Preferred format: Executive summary first, then bullet risks." in outline_human
    assert draft_text in final_state["final_report"]
    assert "Deserializing unregistered type" not in caplog.text


async def test_tc_mem_04_mid_run_preference_update_does_not_affect_active_run(make_gateway):
    pref_store = PreferenceStore(InMemoryStore())
    await pref_store.save(Preferences(report_format="Original format."))

    good_page = web_page(1)
    reuters_hit = SearchHit(title="Reuters", url="https://reuters.com/sym", snippet="")
    reuters_page = page_for_url(
        reuters_hit.url, "Reuters", "Symbotic sells warehouse robots to retailers."
    )
    decision_model = ScriptedModel(
        scripted_replies=[
            {"sub_questions": [{"text": QUESTION, "route": "web"}]},
            {"claims": [{"text": "Symbotic sells warehouse robots.", "unit_number": 1}]},
            {"sub_questions": [{"text": QUESTION, "route": "web"}]},
            {
                "claims": [
                    {"text": "Symbotic sells warehouse robots to retailers.", "unit_number": 1}
                ]
            },
        ],
        replies_by_prompt_text={
            QUESTION: [
                {
                    "found": True,
                    "findings": [
                        {
                            "url": good_page.url,
                            "passage": good_page.text.split(". ")[0] + ".",
                            "answer": "Robots.",
                        }
                    ],
                },
                {
                    "found": True,
                    "findings": [
                        {
                            "url": reuters_page.url,
                            "passage": "Symbotic sells warehouse robots to retailers.",
                            "answer": "Robots.",
                        }
                    ],
                },
            ]
        },
    )
    writer_model = ScriptedModel(
        scripted_replies=[
            {"sections": [{"title": "Products", "sub_question_ids": ["Q1"]}]},
            {"title": "Products", "text": "Symbotic sells warehouse robots. [Q1-F1]"},
            {"sections": [{"title": "Products", "sub_question_ids": ["Q1"]}]},
            {"title": "Products", "text": "Symbotic sells warehouse robots to retailers. [Q1-F1]"},
        ]
    )

    class MidRunMutatingToolbox(RecordingToolbox):
        def __init__(self) -> None:
            super().__init__(
                hits_by_query={QUESTION: [search_hit(1), reuters_hit]},
                pages_by_url={good_page.url: good_page, reuters_page.url: reuters_page},
            )
            self.calls = 0

        async def search(self, query: str, max_results: int = 5) -> list[SearchHit]:
            self.calls += 1
            if self.calls == 1:
                await pref_store.save(
                    Preferences(
                        report_format="Updated format mid-run.",
                        blocked_sources=["example.com"],
                    )
                )
            return await super().search(query, max_results)

    toolbox = MidRunMutatingToolbox()
    reuters_supported = ClaimCheck(
        verdict="supported",
        quote="Symbotic sells warehouse robots to retailers.",
        reason="Stated.",
    )
    graph = build_graph(
        make_gateway(decision_model=decision_model, writer_model=writer_model),
        toolbox,
        checker=FakeChecker(SUPPORTED, reuters_supported),
        checkpointer=MemorySaver(),
        preference_store=pref_store,
    )

    run1_paused = await graph.ainvoke(
        {"topic": TOPIC, "document_ids": []},
        config=research_run_config(TOPIC, uuid4()),
    )
    assert run1_paused["preferences"].report_format == "Original format."
    assert (
        "Preferred format: Original format." in writer_model.received_conversations[0][-1].content
    )
    assert [f.locator for f in run1_paused["findings"]] == [good_page.url]

    toolbox.fetched_urls.clear()
    # Next run picks up the updated preferences cleanly.
    run2_paused = await graph.ainvoke(
        {"topic": TOPIC, "document_ids": []},
        config=research_run_config(TOPIC, uuid4()),
    )
    assert run2_paused["preferences"].report_format == "Updated format mid-run."
    assert (
        "Preferred format: Updated format mid-run."
        in writer_model.received_conversations[2][-1].content
    )
    assert good_page.url not in toolbox.fetched_urls
    assert [f.locator for f in run2_paused["findings"]] == [reuters_page.url]
