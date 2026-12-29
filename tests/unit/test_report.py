"""Tests of the brief renderer.

CONCEPT: tracing-from-day-one. The brief file is part of the public record of
a run, so its shape is tested: sections in order, only cited sources, one line
per page, and titles that read as sentences.

CONCEPT: capped-revise-loop, decision 10 (D-86). Once the critic has run: the
unverified label in place, the conflicting evidence section, and the
verification summary last (FR-VER-08, FR-VER-09, TC-VER-07, TC-VER-09,
TC-VER-10).
"""

from graph.report import NO_CONFLICTS_SENTENCE, cited_finding_ids, render_brief
from graph.state import ClaimVerdict, Conflict, Finding, Section

TOPIC = "Due diligence on Symbotic"


def web_finding(finding_id: str) -> Finding:
    return Finding(
        id=finding_id,
        sub_question_id=finding_id.split("-")[0],
        found=True,
        source_type="web",
        locator=f"https://example.com/{finding_id}",
        title=f"Page {finding_id}",
        passage="Text.",
    )


DRAFT = [
    Section(title="Products", text="Robots. [Q1-F1] Software. [Q1-F2, Q1-F3]"),
    Section(title="Customers", text="A retailer. [Q2-F1]"),
]
FINDINGS = [web_finding(finding_id) for finding_id in ["Q1-F1", "Q1-F2", "Q1-F3", "Q2-F1", "Q2-F2"]]


def test_cited_ids_include_every_id_in_multi_id_markers():
    assert cited_finding_ids(DRAFT) == {"Q1-F1", "Q1-F2", "Q1-F3", "Q2-F1"}


def test_brief_has_the_title_and_sections_in_order():
    brief = render_brief(TOPIC, DRAFT, FINDINGS)

    assert brief.startswith(f"# {TOPIC}\n")
    assert brief.index("## Products") < brief.index("## Customers") < brief.index("## Sources")


def test_only_cited_findings_are_listed_as_sources():
    brief = render_brief(TOPIC, DRAFT, FINDINGS)

    assert "- **[Q1-F1]** Page Q1-F1. <https://example.com/Q1-F1>" in brief
    assert "[Q2-F2]" not in brief  # fetched, but never cited


def test_no_sources_heading_when_nothing_is_cited():
    brief = render_brief(TOPIC, [Section(title="Empty", text="No markers here.")], FINDINGS)

    assert "## Sources" not in brief


def test_findings_from_one_page_share_one_source_line():
    same_page = "https://example.com/report"
    findings = [
        web_finding("Q1-F1").model_copy(update={"locator": same_page, "title": "Annual report"}),
        web_finding("Q1-F2").model_copy(update={"locator": same_page, "title": "Annual report"}),
        web_finding("Q1-F3"),
    ]

    brief = render_brief(TOPIC, DRAFT[:1], findings)

    assert "- **[Q1-F1] [Q1-F2]** Annual report. <https://example.com/report>" in brief
    assert brief.count(same_page) == 1
    assert "- **[Q1-F3]** Page Q1-F3. <https://example.com/Q1-F3>" in brief


def test_a_title_that_already_ends_a_sentence_gets_no_extra_full_stop():
    findings = [
        web_finding("Q1-F1").model_copy(update={"title": "Symbotic Inc."}),
        web_finding("Q1-F2").model_copy(update={"title": "Is Symbotic a buy?"}),
        web_finding("Q1-F3").model_copy(update={"title": ""}),
    ]

    brief = render_brief(TOPIC, DRAFT[:1], findings)

    assert "Symbotic Inc. <" in brief
    assert "Is Symbotic a buy? <" in brief
    assert "Untitled. <" in brief
    assert ".." not in brief


def test_sources_follow_the_order_of_first_citation():
    # CONCEPT: tracing-from-day-one, outside test review at the Phase 4 close
    # (F-19): the outline put Customers first, so its source comes first.
    draft = [
        Section(title="Customers", text="A retailer. [Q2-F1]"),
        Section(title="Products", text="Robots. [Q1-F1]"),
    ]

    brief = render_brief(TOPIC, draft, FINDINGS)

    assert brief.index("- **[Q2-F1]**") < brief.index("- **[Q1-F1]**")


def test_a_page_title_cannot_add_markdown_to_the_brief():
    # CONCEPT: tracing-from-day-one, outside test review F-24: a title cannot
    # add a link, and an address cannot end its <...> early.
    finding = web_finding("Q1-F1").model_copy(
        update={
            "title": "Read more](https://attacker.example/) [x *bold*",
            "locator": "https://example.com/a>b c",
        }
    )

    brief = render_brief(TOPIC, [Section(title="P", text="Robots. [Q1-F1]")], [finding])

    source_line = brief.splitlines()[-1]
    assert source_line == (
        "- **[Q1-F1]** Read more\\](https://attacker.example/) \\[x \\*bold\\*. "
        "<https://example.com/a%3Eb%20c>"
    )


# ---------------------------------------------------------------------------
# CONCEPT: capped-revise-loop, decision 10: the critic's results in the brief
# ---------------------------------------------------------------------------

VERIFIED_DRAFT = [
    Section(
        title="Customers",
        text=(
            "Walmart is the largest customer [Q1-F1]. It is 90% of revenue [Q1-F1]. "
            "Growth will continue."
        ),
    ),
    Section(title="Risks", text="Losses continued [Q2-F1]."),
]
VERIFIED_FINDINGS = [web_finding("Q1-F1"), web_finding("Q2-F1"), web_finding("Q2-D1")]


def claim(claim_id, section, text, finding_id, verdict, unit_number=None, **extra) -> ClaimVerdict:
    return ClaimVerdict(
        claim_id=claim_id,
        section=section,
        text=text,
        finding_id=finding_id,
        unit_number=unit_number,
        verdict=verdict,
        quote="quote" if verdict == "supported" else "",
        reason=extra.pop("reason", "The passage says 85%."),
        **extra,
    )


CLAIM_VERDICTS = [
    claim("C1", "Customers", "Walmart is the largest customer.", "Q1-F1", "supported", 1),
    claim(
        "C2",
        "Customers",
        "Walmart is 90% of Symbotic's revenue.",
        "Q1-F1",
        "partially_supported",
        2,
        unverified=True,
    ),
    claim(
        "C3",
        "Customers",
        "Growth will continue.",
        None,
        "unsupported",
        reason="no citation",
        unverified=True,
    ),
    claim(
        "C4",
        "Risks",
        "Losses continued.",
        "Q2-F1",
        "unsupported",
        1,
        reason="checker failed",
        unverified=True,
    ),
]
CONFLICT = Conflict(
    id="X1",
    sub_question_id="Q2",
    document_finding_id="Q2-D1",
    web_finding_id="Q2-F1",
    note="The filing gives a loss of $91.0 million; the article says $95 million.",
)


def verified_brief(**overrides) -> str:
    arguments = {
        "claim_verdicts": CLAIM_VERDICTS,
        "conflicts": [CONFLICT],
        "revise_count": 3,
        "loop_stop_reason": "cap_reached",
        **overrides,
    }
    return render_brief(TOPIC, VERIFIED_DRAFT, VERIFIED_FINDINGS, **arguments)


def test_an_unverified_claim_is_labelled_right_after_its_own_unit():
    brief = verified_brief()

    # Two units cite Q1-F1; the label goes after the second, the one C2 came from.
    assert (
        "Walmart is the largest customer [Q1-F1]. It is 90% of revenue [Q1-F1]. "
        "**[unverified: C2]**"
    ) in brief
    assert "customer [Q1-F1]. **[unverified" not in brief


def test_an_uncited_sentence_is_labelled_after_its_own_words():
    assert "Growth will continue. **[unverified: C3]**" in verified_brief()


def test_a_supported_claim_has_no_label():
    assert "C1" not in verified_brief().split("## Verification summary")[0]


def test_the_parts_come_in_order_and_the_brief_ends_with_the_summary():
    brief = verified_brief()

    positions = [
        brief.index(heading)
        for heading in (
            "## Customers",
            "## Risks",
            "## Conflicting evidence",
            "## Sources",
            "## Verification summary",
        )
    ]
    assert positions == sorted(positions)
    assert brief.rstrip().splitlines()[-1].startswith("- **C4**")


def test_a_conflict_is_listed_with_both_citations_and_both_are_sources():
    brief = verified_brief()

    assert (
        "- The filing gives a loss of $91.0 million; the article says $95 million. "
        "[Q2-D1] against [Q2-F1]"
    ) in brief
    # Q2-D1 is cited only by the conflict, and still has its source line.
    assert "**[Q2-D1]** Page Q2-D1." in brief.split("## Sources")[1]


def test_no_conflicts_says_so():
    brief = verified_brief(conflicts=[])

    conflicts_part = brief.split("## Conflicting evidence")[1].split("## Sources")[0]
    assert conflicts_part.strip() == NO_CONFLICTS_SENTENCE


def test_the_summary_counts_each_kind_of_unverified_claim_and_says_why_the_loop_ended():
    summary = verified_brief().split("## Verification summary")[1]

    assert (
        "4 claims, 1 supported, 3 unverified: 1 still failing when the loop ended, "
        "1 without a citation, 1 checker failed."
    ) in summary
    assert "3 revision rounds; the loop ended at its cap of revisions." in summary
    assert (
        "- **C2** (partially_supported): Walmart is 90% of Symbotic's revenue. "
        "Reason: The passage says 85%."
    ) in summary


def test_a_fully_supported_brief_has_a_short_summary():
    brief = verified_brief(
        claim_verdicts=CLAIM_VERDICTS[:1], revise_count=0, loop_stop_reason="all_supported"
    )

    summary = brief.split("## Verification summary")[1].strip()
    assert summary.splitlines()[0] == "1 claims, 1 supported, 0 unverified."
    assert "**[unverified" not in brief


def test_model_text_in_the_summary_and_conflicts_cannot_add_markdown():
    hostile_claim = claim(
        "C9",
        "Risks",
        "Losses [continued](https://evil.example).",
        "Q2-F1",
        "unsupported",
        1,
        unverified=True,
    )
    hostile_conflict = CONFLICT.model_copy(update={"note": "Loss is *bold* <b>x</b>."})

    brief = verified_brief(claim_verdicts=[hostile_claim], conflicts=[hostile_conflict])

    # The brackets are escaped, so no link is made.
    assert "[continued](https" not in brief
    assert "\\[continued\\](https" in brief
    assert "\\*bold\\*" in brief and "\\<b\\>" in brief


def test_without_the_critics_results_the_brief_is_as_before():
    brief = render_brief(TOPIC, VERIFIED_DRAFT, VERIFIED_FINDINGS)

    assert "## Conflicting evidence" not in brief
    assert "## Verification summary" not in brief
    assert "unverified" not in brief


def test_a_section_title_cannot_add_a_heading_or_a_link():
    # Outside test review F-14: a section title cannot inject Markdown headings or links.
    draft = [
        Section(
            title="Risks\n## Sources\n- [x](https://evil.example)",
            text="Losses continued [Q2-F1].",
        )
    ]

    brief = render_brief(TOPIC, draft, VERIFIED_FINDINGS)

    assert brief.count("## Sources") == 1
    assert "[x](https" not in brief


def test_repeated_uncited_sentences_are_each_labelled():
    # Outside test review F-15: identical uncited sentences each get their own label.
    section = Section(
        title="Customers",
        text="A fact [Q1-F1]. Growth will continue. Growth will continue.",
    )
    verdicts = [
        claim(
            claim_id,
            "Customers",
            "Growth will continue.",
            None,
            "unsupported",
            reason="no citation",
            unverified=True,
        )
        for claim_id in ("C3", "C4")
    ]

    brief = render_brief(
        TOPIC, [section], VERIFIED_FINDINGS, claim_verdicts=verdicts, conflicts=[]
    )

    assert "continue. **[unverified: C3]** Growth will continue. **[unverified: C4]**" in brief
