"""The brief as Markdown: sections, then the sources the brief actually cites.

CONCEPT: tracing-from-day-one. A run's record is its trace plus the brief it
produced. render_brief() is the one place that turns run state into a
readable brief: the phase notebooks use it to write their brief files, and
phase 6's finalize node uses it to build final_report.

Only cited findings are listed as sources, so the list says which evidence the
brief rests on, not everything the researcher fetched. From Phase 2 several
findings often come from one page, so the list has one line per page, naming
every cited finding taken from it; each [Q2-F1] in the text still points to
exactly one line. Pages are listed in the order the brief first cites them.

A page's title and address come from the page, so they cannot add Markdown of
their own: the title's Markdown characters are escaped, and the address cannot
end its <...> early (outside test review at the Phase 4 close, F-19 and F-24).

CONCEPT: capped-revise-loop, decision 10 (D-86). Once the critic has run, the
brief carries what it found, built here from state with no model call:

- a claim still failing gets **[unverified: C7]** right after its cited unit
  (found by the unit number the critic recorded) or, for an uncited sentence,
  right after that sentence, which is kept word for word;
- a "Conflicting evidence" section after the sections: each conflict as
  P-09's note with both citations, or a sentence saying there are none
  (FR-VER-08, AC-3);
- the "Verification summary" last, after Sources, so the brief ends with it
  (FR-VER-09): the counts, the revision rounds, why the loop ended, and one
  line per unverified claim with its reason.

Without the critic's results (the earlier phases' notebooks) the brief is
exactly what it was.
"""

import re

from graph.cited_units import cut_into_units
from graph.claim_checks import CHECKER_FAILED_REASON
from graph.nodes.critic import NO_CITATION_REASON
from graph.nodes.writer import MARKER_PATTERN
from graph.state import ClaimVerdict, Conflict, Finding, LoopStopReason, Section

SENTENCE_END = (".", "?", "!")
# Characters that would start Markdown inside a title: links, emphasis, code,
# raw HTML, tables, headings. Backslash first, so the escapes themselves are not escaped.
MARKDOWN_CHARACTERS = "\\`*_[]<>|~#"
# Characters that would end an autolink (<...>) early or break it.
AUTOLINK_BREAKERS = {"<": "%3C", ">": "%3E", " ": "%20"}
NO_CONFLICTS_SENTENCE = "No conflicts were found between the documents and the web sources."
# Why the loop ended, as the summary says it (D-79, D-83).
LOOP_END_PHRASES: dict[str, str] = {
    "all_supported": "the loop ended with nothing left that a revision could fix",
    "cap_reached": "the loop ended at its cap of revisions",
    "no_progress": "stopped early: a revision round fixed nothing",
    "budget": "stopped early: the next round did not fit the run's budget",
    "": "the loop had not ended",
}


def cited_ids_in_order(draft: list[Section], conflicts: list[Conflict] = ()) -> list[str]:
    """Every finding id cited in the draft, then in the conflicts, once each, in order."""
    cited_ids: dict[str, None] = {}
    for section in draft:
        for marker_match in MARKER_PATTERN.finditer(section.text):
            for cited_id in marker_match.group(1).split(","):
                cited_ids.setdefault(cited_id.strip())
    for conflict in conflicts:
        cited_ids.setdefault(conflict.document_finding_id)
        cited_ids.setdefault(conflict.web_finding_id)
    return list(cited_ids)


def cited_finding_ids(draft: list[Section]) -> set[str]:
    """Every finding id that appears in a marker anywhere in the draft."""
    return set(cited_ids_in_order(draft))


def escape_markdown(text: str) -> str:
    """The text with every Markdown character escaped, so it shows as written."""
    return "".join(
        f"\\{character}" if character in MARKDOWN_CHARACTERS else character for character in text
    )


def autolink_target(locator: str) -> str:
    """The locator with the characters that would break <...> percent-encoded."""
    return "".join(AUTOLINK_BREAKERS.get(character, character) for character in locator)


def source_title(finding: Finding) -> str:
    """The page title as a sentence: a full stop only if it has no ending of its own."""
    title = finding.title.strip() or "Untitled"
    title = title if title.endswith(SENTENCE_END) else f"{title}."
    return escape_markdown(" ".join(title.split()))


def source_lines(cited_findings: list[Finding]) -> list[str]:
    """One line per page, in the order pages are first cited, with all its finding ids."""
    findings_by_page: dict[str, list[Finding]] = {}
    for finding in cited_findings:
        findings_by_page.setdefault(finding.locator, []).append(finding)
    return [
        f"- **{' '.join(f'[{finding.id}]' for finding in page_findings)}** "
        f"{source_title(page_findings[0])} <{autolink_target(locator)}>"
        for locator, page_findings in findings_by_page.items()
    ]


def unverified_label(claim_ids: list[str]) -> str:
    """The inline label for one or more claims still failing at the same place."""
    return f" **[unverified: {', '.join(claim_ids)}]**"


def labelled_section_text(section: Section, claim_verdicts: list[ClaimVerdict]) -> str:
    """The section's text with each unverified claim labelled where it stands (D-86).

    A cited claim is labelled after its unit, cut exactly as the critic cut
    it: the text has not changed since the loop ended. An uncited sentence is
    labelled after its own words. A claim whose place cannot be found (it
    should not happen) is still listed in the verification summary.
    """
    unverified_here = [
        verdict
        for verdict in claim_verdicts
        if verdict.section == section.title and verdict.unverified
    ]
    if not unverified_here:
        return section.text
    cut_section = cut_into_units(section.text)
    units_by_number = {unit.number: unit for unit in cut_section.units}
    uncited_search_start = cut_section.units[-1].end if cut_section.units else 0
    claim_ids_by_position: dict[int, list[str]] = {}
    for verdict in unverified_here:
        position = None
        if verdict.unit_number in units_by_number:
            position = units_by_number[verdict.unit_number].end
        elif verdict.finding_id is None:
            found_at = section.text.find(verdict.text, uncited_search_start)
            if found_at != -1:
                position = found_at + len(verdict.text)
                # Advance past this match so repeated uncited sentences get separate labels (F-15).
                uncited_search_start = position
        if position is not None:
            claim_ids_by_position.setdefault(position, []).append(verdict.claim_id)

    labelled_text = section.text
    # From the end backwards, so each insertion leaves the earlier positions valid.
    for position in sorted(claim_ids_by_position, reverse=True):
        labelled_text = (
            labelled_text[:position]
            + unverified_label(claim_ids_by_position[position])
            + labelled_text[position:]
        )
    return labelled_text


def conflict_lines(conflicts: list[Conflict]) -> list[str]:
    """One line per conflict: P-09's note, escaped, with both citations (FR-VER-08)."""
    if not conflicts:
        return [NO_CONFLICTS_SENTENCE]
    return [
        f"- {escape_markdown(' '.join(conflict.note.split()))} "
        f"[{conflict.document_finding_id}] against [{conflict.web_finding_id}]"
        for conflict in conflicts
    ]


def is_checker_failure(reason: str) -> bool:
    """True when the claim failed because the checker failed (including two-finding notes, F-6)."""
    return reason == CHECKER_FAILED_REASON or reason.startswith(f"{CHECKER_FAILED_REASON} (")


def verification_summary_lines(
    claim_verdicts: list[ClaimVerdict], revise_count: int, loop_stop_reason: LoopStopReason
) -> list[str]:
    """The counts, the rounds, why the loop ended, and each unverified claim (FR-VER-09)."""
    unverified = [verdict for verdict in claim_verdicts if verdict.unverified]
    supported_count = sum(verdict.passed for verdict in claim_verdicts)
    without_citation = sum(verdict.reason == NO_CITATION_REASON for verdict in unverified)
    checker_failed = sum(is_checker_failure(verdict.reason) for verdict in unverified)
    still_failing = len(unverified) - without_citation - checker_failed

    counts = (
        f"{len(claim_verdicts)} claims, {supported_count} supported, {len(unverified)} unverified"
    )
    if unverified:
        kinds = [
            f"{count} {description}"
            for count, description in (
                (still_failing, "still failing when the loop ended"),
                (without_citation, "without a citation"),
                (checker_failed, "checker failed"),
            )
            if count
        ]
        counts += f": {', '.join(kinds)}"
    rounds = "1 revision round" if revise_count == 1 else f"{revise_count} revision rounds"
    summary_lines = [
        f"{counts}.",
        "",
        f"{rounds}; {LOOP_END_PHRASES.get(loop_stop_reason, loop_stop_reason)}.",
    ]
    if unverified:
        summary_lines.append("")
        summary_lines += [
            f"- **{verdict.claim_id}** ({verdict.verdict}): "
            f"{escape_markdown(' '.join(verdict.text.split()))} "
            f"Reason: {escape_markdown(' '.join(verdict.reason.split()))}"
            for verdict in unverified
        ]
    return summary_lines


def section_heading(title: str) -> str:
    """One-line Markdown-escaped section title so headings cannot inject structure (F-14)."""
    return escape_markdown(" ".join(title.split()))


# Line-leading ATX/Setext headings, links/images, HTML/autolinks, ref links (F-12).
SECTION_HEADING_LINE_PATTERN = re.compile(r"(?m)^([ \t]*)(#+)")
SECTION_SETEXT_LINE_PATTERN = re.compile(r"(?m)^([ \t]*)(={2,}|-{2,})([ \t]*)$")
SECTION_REF_LINK_PATTERN = re.compile(r"(?m)^([ \t]*)\[([^\]]+)\]:")
SECTION_IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
SECTION_LINK_PATTERN = re.compile(r"\[([^\]]*)\]\([^)]*\)")
BUDGET_NO_CONFLICTS_SENTENCE = (
    "Conflict check did not run because the run stopped at its request budget."
)


def sanitise_section_text(text: str) -> str:
    """Keep prose and [Q1-F1] markers, stripping injected headings, HTML, and links (F-12)."""
    cleaned = SECTION_IMAGE_PATTERN.sub(r"\1", text)
    cleaned = SECTION_LINK_PATTERN.sub(r"[\1]", cleaned)
    cleaned = cleaned.replace("<", "&lt;")
    cleaned = SECTION_REF_LINK_PATTERN.sub(r"\1\\[\2]:", cleaned)
    cleaned = SECTION_SETEXT_LINE_PATTERN.sub(r"\1\\\2\3", cleaned)
    return SECTION_HEADING_LINE_PATTERN.sub(
        lambda match: f"{match.group(1)}\\{match.group(2)}", cleaned
    )


def render_brief(
    topic: str,
    draft: list[Section],
    findings: list[Finding],
    *,
    claim_verdicts: list[ClaimVerdict] | None = None,
    conflicts: list[Conflict] | None = None,
    revise_count: int = 0,
    loop_stop_reason: LoopStopReason = "",
) -> str:
    """The brief as Markdown: title, sections, then, once the critic has run,
    conflicting evidence; then sources; then the verification summary last."""
    verified = claim_verdicts is not None
    brief_lines = [f"# {section_heading(topic)}", ""]
    for section in draft:
        section_text = labelled_section_text(section, claim_verdicts) if verified else section.text
        section_text = sanitise_section_text(section_text)
        brief_lines += [f"## {section_heading(section.title)}", "", section_text.strip(), ""]
    if verified:
        conflicts_body = (
            [BUDGET_NO_CONFLICTS_SENTENCE]
            if conflicts is None and loop_stop_reason == "budget"
            else conflict_lines(conflicts or [])
        )
        brief_lines += ["## Conflicting evidence", "", *conflicts_body, ""]

    findings_by_id = {finding.id: finding for finding in findings}
    cited_findings = [
        findings_by_id[cited_id]
        for cited_id in cited_ids_in_order(draft, conflicts or [])
        if cited_id in findings_by_id
    ]
    if cited_findings:
        brief_lines += ["## Sources", "", *source_lines(cited_findings), ""]
    if verified:
        brief_lines += [
            "## Verification summary",
            "",
            *verification_summary_lines(claim_verdicts, revise_count, loop_stop_reason),
            "",
        ]
    return "\n".join(brief_lines)
