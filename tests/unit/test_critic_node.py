"""The critic node: one round of the capped revise loop (D-77 to D-86).

CONCEPT: capped-revise-loop. The decision model is a ScriptedModel (P-07 and
P-09 replies, in the order the node asks) and the checker is the fake from
test_claim_checks, so no model or server is reached. Concurrency is 1 so
the scripted replies are taken in a fixed order. The tests follow the round:
claims from cited units (TC-VER-01), uncited text failed with no call
(TC-VER-04), each claim checked once (TC-VER-02), only revised sections
checked again (TC-WRT-04), every way the loop ends (TC-VER-06, TC-VER-07),
and P-09's conflicts in round 0 only (TC-VER-08, TC-VER-09).
"""

import pytest
from langchain_core.runnables import RunnableLambda

from graph.citation_checker_client import CitationCheckerUnavailable, ClaimCheckError
from graph.claim_checks import CriticError
from graph.llm import MODEL_CALL_BUDGET_KEY, ModelCallBudget
from graph.nodes.critic import NO_CITATION_REASON, critic_node
from graph.report import render_brief
from graph.state import ClaimVerdict, Finding, Section, SubQuestion
from shared.claim_check import ClaimCheck
from tests.conftest import ScriptedModel
from tests.unit.test_claim_checks import FakeChecker

FINDINGS = [
    Finding(
        id="Q1-F1",
        sub_question_id="Q1",
        found=True,
        source_type="web",
        passage="Walmart, our largest customer, accounted for approximately 85% of revenue.",
    ),
    Finding(
        id="Q1-D1",
        sub_question_id="Q1",
        found=True,
        source_type="document",
        passage="Walmart is our largest customer.",
    ),
    Finding(
        id="Q2-F1",
        sub_question_id="Q2",
        found=True,
        source_type="web",
        passage="We reported a net loss of $91.0 million.",
    ),
]
SUB_QUESTIONS = [
    SubQuestion(id="Q1", text="Who are Symbotic's customers?", route="both"),
    SubQuestion(id="Q2", text="Is Symbotic profitable?", route="web"),
]
CUSTOMERS = Section(
    title="Customers",
    text=(
        "Walmart is the largest customer [Q1-F1]. It accounted for 85% of revenue "
        "[Q1-D1]. The outlook is bright."
    ),
)
RISKS = Section(title="Risks", text="Losses continued [Q2-F1].")
SUPPORTED = ClaimCheck(verdict="supported", quote="approximately 85% of revenue", reason="R.")
SUPPORTED_DOC = ClaimCheck(
    verdict="supported", quote="Walmart is our largest customer", reason="R."
)
SUPPORTED_RISKS = ClaimCheck(verdict="supported", quote="net loss of $91.0 million", reason="R.")
UNSUPPORTED = ClaimCheck(verdict="unsupported", quote="", reason="Not stated.")
NO_CONFLICTS = {"conflicts": []}


def claims_reply(*claims: tuple[str, int]) -> dict:
    return {"claims": [{"text": text, "unit_number": unit} for text, unit in claims]}


def verdict(claim_id, section, text, finding_id, verdict_name, **extra) -> ClaimVerdict:
    quote = "quote" if verdict_name == "supported" else ""
    return ClaimVerdict(
        claim_id=claim_id,
        section=section,
        text=text,
        finding_id=finding_id,
        verdict=verdict_name,
        quote=quote,
        reason=extra.pop("reason", "R."),
        **extra,
    )


async def run_critic(
    make_gateway, state, decision_replies, checker, *, max_revisions=3, budget=None
):
    """The node inside a run, as the graph calls it; returns its update and the model."""
    decision_model = ScriptedModel(scripted_replies=list(decision_replies))
    gateway = make_gateway(decision_model=decision_model)

    async def call(_: object):
        return await critic_node(
            state,
            gateway=gateway,
            checker=checker,
            concurrency=1,
            max_revisions=max_revisions,
        )

    config = {"configurable": {MODEL_CALL_BUDGET_KEY: budget}} if budget else {}
    update = await RunnableLambda(call).ainvoke(None, config=config)
    return update, decision_model


# Only Q2: no sub-question has both kinds of finding, so P-09 does not run.
WEB_ONLY_QUESTIONS = [SUB_QUESTIONS[1]]


def round_zero_state(*sections: Section, sub_questions=SUB_QUESTIONS) -> dict:
    return {"draft": list(sections), "findings": FINDINGS, "sub_questions": sub_questions}


async def test_round_zero_numbers_claims_in_draft_order_with_ids_from_the_units(make_gateway):
    checker = FakeChecker(SUPPORTED, UNSUPPORTED, SUPPORTED_RISKS)

    update, decision_model = await run_critic(
        make_gateway,
        round_zero_state(CUSTOMERS, RISKS),
        [
            claims_reply(
                ("Walmart is the largest customer.", 1), ("Walmart is 85% of revenue.", 2)
            ),
            claims_reply(("Losses continued.", 1)),
            NO_CONFLICTS,
        ],
        checker,
    )

    verdicts = update["claim_verdicts"]
    assert [(v.claim_id, v.section, v.finding_id, v.verdict) for v in verdicts] == [
        ("C1", "Customers", "Q1-F1", "supported"),
        ("C2", "Customers", "Q1-D1", "unsupported"),
        ("C3", "Customers", None, "unsupported"),
        ("C4", "Risks", "Q2-F1", "supported"),
    ]
    # Each claim keeps the unit it came from, for its label in the brief (D-86).
    assert [v.unit_number for v in verdicts] == [1, 2, None, 1]
    # TC-VER-04: the uncited sentence failed without reaching the checker.
    assert (verdicts[2].text, verdicts[2].reason) == ("The outlook is bright.", NO_CITATION_REASON)
    assert len(checker.sent) == 3
    # The loop goes on: one revision round, nothing labelled yet.
    assert (update["revise_count"], update["loop_stop_reason"]) == (1, "")
    assert not any(v.unverified for v in verdicts)
    assert update["conflicts"] == []
    assert len(decision_model.received_conversations) == 3  # two P-07, one P-09


async def test_no_finding_id_reaches_p07(make_gateway):
    _, decision_model = await run_critic(
        make_gateway,
        round_zero_state(RISKS, sub_questions=WEB_ONLY_QUESTIONS),
        [claims_reply(("Losses continued.", 1))],
        FakeChecker(SUPPORTED),
    )

    p07_prompt = decision_model.received_conversations[0][-1].content
    assert "Q2-F1" not in p07_prompt
    assert '<unit number="1">\nLosses continued.\n</unit>' in p07_prompt


async def test_everything_supported_ends_the_loop_without_a_revision(make_gateway):
    update, _ = await run_critic(
        make_gateway,
        round_zero_state(RISKS, sub_questions=WEB_ONLY_QUESTIONS),
        [claims_reply(("Losses continued.", 1))],
        FakeChecker(SUPPORTED_RISKS),
    )

    assert (update["revise_count"], update["loop_stop_reason"]) == (0, "all_supported")
    assert [v.verdict for v in update["claim_verdicts"]] == ["supported"]


async def test_a_unit_number_that_names_no_unit_gets_the_schema_retry(make_gateway):
    update, decision_model = await run_critic(
        make_gateway,
        round_zero_state(RISKS, sub_questions=WEB_ONLY_QUESTIONS),
        [claims_reply(("Losses continued.", 5)), claims_reply(("Losses continued.", 1))],
        FakeChecker(SUPPORTED),
    )

    assert len(decision_model.received_conversations) == 2
    assert "did not fit" in decision_model.received_conversations[1][-1].content
    assert update["claim_verdicts"][0].finding_id == "Q2-F1"


async def test_a_unit_with_no_claim_is_checked_whole(make_gateway):
    checker = FakeChecker(SUPPORTED, UNSUPPORTED)

    update, _ = await run_critic(
        make_gateway,
        round_zero_state(
            Section(title="Customers", text=CUSTOMERS.text.replace(" The outlook is bright.", ""))
        ),
        [claims_reply(("Walmart is the largest customer.", 1)), NO_CONFLICTS],
        checker,
    )

    assert [sent_claim for sent_claim, _ in checker.sent] == [
        "Walmart is the largest customer.",
        "It accounted for 85% of revenue.",
    ]
    assert update["claim_verdicts"][1].finding_id == "Q1-D1"


async def test_a_unit_citing_two_findings_names_the_second_in_the_reason(make_gateway):
    two_ids = Section(title="Customers", text="Walmart is the largest customer [Q1-F1, Q1-D1].")
    checker = FakeChecker(
        ClaimCheck(verdict="supported", quote="Walmart is our largest customer", reason="Stated.")
    )

    update, _ = await run_critic(
        make_gateway,
        round_zero_state(two_ids),
        [claims_reply(("Walmart is the largest customer.", 1)), NO_CONFLICTS],
        checker,
    )

    claim_verdict = update["claim_verdicts"][0]
    assert (claim_verdict.finding_id, claim_verdict.verdict) == ("Q1-F1", "supported")
    assert claim_verdict.reason == "Stated. (also cites Q1-D1)"
    assert FINDINGS[1].passage in checker.sent[0][1]


def revised_state(previous_verdicts, revise_count=1) -> dict:
    revised_customers = Section(
        title="Customers",
        text="Walmart is the largest customer [Q1-F1]. Walmart is our largest customer [Q1-D1].",
    )
    return {
        "draft": [revised_customers, RISKS],
        "findings": FINDINGS,
        "sub_questions": SUB_QUESTIONS,
        "claim_verdicts": previous_verdicts,
        "revise_count": revise_count,
    }


PREVIOUS_ROUND = [
    verdict("C1", "Customers", "Walmart is the largest customer.", "Q1-F1", "supported"),
    verdict("C2", "Customers", "Walmart is 85% of revenue.", "Q1-D1", "unsupported"),
    verdict(
        "C3", "Customers", "The outlook is bright.", None, "unsupported", reason=NO_CITATION_REASON
    ),
    verdict("C4", "Risks", "Losses continued.", "Q2-F1", "supported"),
]


async def test_a_revision_round_checks_only_the_revised_section_and_renumbers(make_gateway):
    checker = FakeChecker(SUPPORTED, SUPPORTED_DOC)

    update, decision_model = await run_critic(
        make_gateway,
        revised_state(PREVIOUS_ROUND),
        [
            claims_reply(
                ("Walmart is the largest customer.", 1), ("Walmart is our largest customer.", 2)
            )
        ],
        checker,
    )

    verdicts = update["claim_verdicts"]
    assert [(v.claim_id, v.section, v.text) for v in verdicts] == [
        ("C1", "Customers", "Walmart is the largest customer."),
        ("C2", "Customers", "Walmart is our largest customer."),
        ("C3", "Risks", "Losses continued."),  # kept from the last round (D-83)
    ]
    # TC-WRT-04: Risks was not split or checked again; P-09 is round 0 only.
    assert len(checker.sent) == 2
    assert len(decision_model.received_conversations) == 1
    assert "conflicts" not in update
    assert update["loop_stop_reason"] == "all_supported"


async def test_a_round_that_fixes_nothing_ends_the_loop_with_failures_labelled(make_gateway):
    update, _ = await run_critic(
        make_gateway,
        revised_state(PREVIOUS_ROUND),
        [claims_reply(("Walmart is the largest customer.", 1), ("Walmart is 85% of revenue.", 2))],
        FakeChecker(UNSUPPORTED, UNSUPPORTED),
    )

    assert update["loop_stop_reason"] == "no_progress"
    assert update["revise_count"] == 1
    failed = [v for v in update["claim_verdicts"] if not v.passed]
    assert failed and all(v.unverified for v in failed)


async def test_the_cap_ends_the_loop_with_failures_labelled(make_gateway):
    update, _ = await run_critic(
        make_gateway,
        revised_state(PREVIOUS_ROUND, revise_count=3),
        [claims_reply(("Walmart is the largest customer.", 1), ("Walmart is 85% of revenue.", 2))],
        FakeChecker(SUPPORTED, UNSUPPORTED),
        max_revisions=3,
    )

    assert (update["loop_stop_reason"], update["revise_count"]) == ("cap_reached", 3)
    labelled = [v for v in update["claim_verdicts"] if v.unverified]
    assert [v.text for v in labelled] == ["Walmart is 85% of revenue."]
    # Supported claims are never labelled.
    assert all(v.passed for v in update["claim_verdicts"] if not v.unverified)


async def test_a_next_round_the_budget_cannot_afford_ends_the_loop(make_gateway):
    # Round 0 sends 2 requests (P-07, one check); the next round could need
    # (1 section x 2 calls) x 2 + 1 check = 5, and 2 + 5 is over a ceiling of 6.
    budget = ModelCallBudget(limit=6)

    update, _ = await run_critic(
        make_gateway,
        round_zero_state(RISKS, sub_questions=WEB_ONLY_QUESTIONS),
        [claims_reply(("Losses continued.", 1))],
        FakeChecker(UNSUPPORTED),
        budget=budget,
    )

    assert update["loop_stop_reason"] == "budget"
    assert update["claim_verdicts"][0].unverified
    assert budget.requests_sent == 2


async def test_when_the_loop_goes_on_the_budget_makes_room_for_the_writer(make_gateway):
    budget = ModelCallBudget(limit=200)
    budget.limit = 10  # lowered to a plan; the ceiling stays 200

    update, _ = await run_critic(
        make_gateway,
        round_zero_state(RISKS, sub_questions=WEB_ONLY_QUESTIONS),
        [claims_reply(("Losses continued.", 1))],
        FakeChecker(UNSUPPORTED),
        budget=budget,
    )

    assert update["loop_stop_reason"] == ""
    # 2 sent, plus the next round's worst case of 5.
    assert budget.limit == 7


async def test_a_checker_failure_alone_is_not_sent_to_the_writer(make_gateway):
    from graph.citation_checker_client import ClaimCheckError

    update, _ = await run_critic(
        make_gateway,
        round_zero_state(RISKS, sub_questions=WEB_ONLY_QUESTIONS),
        [claims_reply(("Losses continued.", 1))],
        FakeChecker(ClaimCheckError("retries used up")),
    )

    # Nothing a revision could fix: the loop ends, the claim stays labelled.
    assert update["loop_stop_reason"] == "all_supported"
    assert update["revise_count"] == 0
    assert update["claim_verdicts"][0].unverified


async def test_p09_keeps_only_conflicts_between_a_document_and_a_web_finding(make_gateway):
    conflicts_reply = {
        "conflicts": [
            {"document_finding_id": "Q1-D1", "web_finding_id": "Q1-F1", "note": "They differ."},
            {"document_finding_id": "Q1-F1", "web_finding_id": "Q1-D1", "note": "Swapped ids."},
            {"document_finding_id": "Q1-D1", "web_finding_id": "Q2-F1", "note": "Other question."},
        ]
    }

    update, decision_model = await run_critic(
        make_gateway,
        round_zero_state(RISKS),
        [claims_reply(("Losses continued.", 1)), conflicts_reply],
        FakeChecker(SUPPORTED),
    )

    assert [
        (c.id, c.sub_question_id, c.document_finding_id, c.web_finding_id)
        for c in update["conflicts"]
    ] == [("X1", "Q1", "Q1-D1", "Q1-F1")]
    # Only Q1 has both kinds of finding, so P-09 ran once.
    p09_prompts = [c[-1].content for c in decision_model.received_conversations[1:]]
    assert len(p09_prompts) == 1 and p09_prompts[0].startswith("Question: Who are")


async def test_p09_alongside_the_checks_fits_the_budget_of_that_step(make_gateway):
    # Found in the Phase 5 live run: the checks' step was sized for the checks
    # alone, so P-09's requests, made at the same time, used up its room and
    # the run stopped. The step now holds both (D-79, D-85).
    budget = ModelCallBudget(limit=200)
    budget.limit = 10  # lowered to a plan; the ceiling stays 200

    update, _ = await run_critic(
        make_gateway,
        round_zero_state(RISKS),
        [claims_reply(("Losses continued.", 1)), NO_CONFLICTS],
        FakeChecker(SUPPORTED_RISKS),
        budget=budget,
    )

    # P-07 (1), P-09 (1), and one check (1): all sent, none refused.
    assert budget.requests_sent == 3
    assert update["loop_stop_reason"] == "all_supported"
    assert update["conflicts"] == []


async def test_two_sections_with_one_title_are_both_checked(make_gateway):
    # Outside test review F-1: duplicate titles must not overwrite an earlier section.
    first = Section(title="Customers", text="Walmart is the largest customer [Q1-F1].")
    second = Section(title="Customers", text="Losses continued [Q2-F1].")
    update, decision_model = await run_critic(
        make_gateway,
        round_zero_state(first, second, sub_questions=WEB_ONLY_QUESTIONS),
        [
            claims_reply(("Walmart is the largest customer.", 1)),
            claims_reply(("Losses continued.", 1)),
        ],
        FakeChecker(
            SUPPORTED,
            ClaimCheck(verdict="supported", quote="net loss of $91.0 million", reason="R."),
        ),
    )

    assert len(decision_model.received_conversations) == 2
    assert [v.finding_id for v in update["claim_verdicts"]] == ["Q1-F1", "Q2-F1"]


async def test_a_dead_checker_stops_the_critic_with_critic_error(make_gateway):
    # Outside test review F-4, D-92: CriticError is unwrapped from TaskGroups.
    with pytest.raises(CriticError, match="cannot go on"):
        await run_critic(
            make_gateway,
            round_zero_state(RISKS, sub_questions=WEB_ONLY_QUESTIONS),
            [claims_reply(("Losses continued.", 1))],
            FakeChecker(CitationCheckerUnavailable("citation-checker-mcp stopped answering")),
        )


async def test_a_round_that_fixes_some_claims_goes_on(make_gateway):
    # Outside test review F-5: partial improvement (2 failed -> 1 failed) keeps the loop going.
    two_failing = [
        verdict("C1", "Customers", "Walmart is the largest customer.", "Q1-F1", "supported"),
        verdict("C2", "Customers", "Walmart is 85% of revenue.", "Q1-D1", "unsupported"),
        verdict(
            "C3",
            "Customers",
            "The outlook is bright.",
            None,
            "unsupported",
            reason=NO_CITATION_REASON,
        ),
        verdict("C4", "Risks", "Losses continued.", "Q2-F1", "supported"),
    ]
    revised = Section(
        title="Customers",
        text="Walmart is the largest customer [Q1-F1]. Walmart is 90% of revenue [Q1-D1].",
    )
    update, _ = await run_critic(
        make_gateway,
        {
            "draft": [revised, RISKS],
            "findings": FINDINGS,
            "sub_questions": SUB_QUESTIONS,
            "claim_verdicts": two_failing,
            "revise_count": 1,
        },
        [
            claims_reply(
                ("Walmart is the largest customer.", 1), ("Walmart is 90% of revenue.", 2)
            )
        ],
        FakeChecker(SUPPORTED, UNSUPPORTED),
    )

    assert (update["loop_stop_reason"], update["revise_count"]) == ("", 2)
    assert not any(v.unverified for v in update["claim_verdicts"])
    assert [v.claim_id for v in update["claim_verdicts"]] == ["C1", "C2", "C3"]


async def test_a_checker_failure_on_a_two_finding_unit_is_counted_as_checker_failed(make_gateway):
    # Outside test review F-6: "(also cites ...)" must not break the summary's count.
    two_ids = Section(title="Customers", text="Walmart is the largest customer [Q1-F1, Q1-D1].")
    update, _ = await run_critic(
        make_gateway,
        round_zero_state(two_ids),
        [claims_reply(("Walmart is the largest customer.", 1)), NO_CONFLICTS],
        FakeChecker(ClaimCheckError("retries used up")),
    )

    brief = render_brief(
        "T",
        [two_ids],
        FINDINGS,
        claim_verdicts=update["claim_verdicts"],
        conflicts=[],
        revise_count=0,
        loop_stop_reason=update["loop_stop_reason"],
    )
    assert "1 checker failed" in brief


async def test_a_revision_with_more_claims_than_estimated_ends_gracefully_with_budget(
    make_gateway,
):
    # Outside test review F-8, D-93: if P-05/P-07 expands claims past the ceiling, end as "budget".
    budget = ModelCallBudget(limit=7)
    budget.requests_sent = 3
    state = {
        "draft": [Section(title="Risks", text="Losses continued [Q2-F1]. Losses grew [Q2-F1].")],
        "findings": FINDINGS,
        "sub_questions": WEB_ONLY_QUESTIONS,
        "revise_count": 1,
        "claim_verdicts": [verdict("C1", "Risks", "Losses continued.", "Q2-F1", "unsupported")],
    }
    four = claims_reply(
        ("Losses continued.", 1),
        ("Losses were large.", 1),
        ("Losses grew.", 2),
        ("Losses grew fast.", 2),
    )

    update, _ = await run_critic(
        make_gateway, state, [four], FakeChecker(*[UNSUPPORTED] * 4), budget=budget
    )

    assert update["loop_stop_reason"] == "budget"
    assert len(update["claim_verdicts"]) == 4
    assert all(v.unverified for v in update["claim_verdicts"])
