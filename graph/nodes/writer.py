"""The writer node: outline first, then one checked section per model call.

CONCEPT: sequential-graph. The writer makes 1 + N model calls on the writer
tier: one outline call (P-03), then one call per section (P-04). Each section
call sees only the findings of that section's sub-questions (FR-WRT-03), and
everything the model returns is checked in code before it enters the draft.

Requirements: FR-WRT-01 (one call per section), FR-WRT-03 (only that
section's findings reach the writer).

CONCEPT: capped-revise-loop (D-83). When the critic sends failed claims back,
the writer runs again in revise mode: no outline, no new sections, one P-05
call for each section holding a claim that needs revision, with that
section's findings only. Every other section is returned untouched. The
revision gets P-04's marker check, and a change to a sentence that did not
fail is logged as a warning for the trace, not treated as an error
(PROMPTS.md, P-05). Requirements: FR-WRT-04, FR-VER-05.
"""

import logging
import re
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from graph.llm import ModelGateway, restore_planned_budget
from graph.prompts import writer as writer_prompts
from graph.run_budget import feedback_revision_requests, fit_budget_to_step
from graph.schemas import Outline, OutlineSection, SectionDraft
from graph.state import ClaimVerdict, Finding, Section, SubQuestion

logger = logging.getLogger(__name__)

# A citation marker in the text: one id, [Q2-F1], or several separated by
# commas, [Q2-F1, Q2-F3]. P-04 asks for one id per sentence, but the first live
# run showed the model sometimes lists two; both forms must be checked.
MARKER_PATTERN = re.compile(r"\s?\[([A-Za-z0-9-]+(?:\s*,\s*[A-Za-z0-9-]+)*)\]")


class WriterError(RuntimeError):
    """The writer had no evidence to write from."""


async def writer_node(
    state: Mapping[str, Any],
    *,
    gateway: ModelGateway,
) -> dict[str, Any]:
    """Outline, check the outline, then write each section from its own findings.

    On rejection feedback, revise every section with P-06 first; in the critic
    revise loop, revise the sections with failed claims via P-05 instead.
    """
    if is_feedback_revision(state):
        return await revise_with_feedback(state, gateway)
    if is_revision(state):
        return await revise_sections(state, gateway)
    restore_planned_budget(state.get("planned_budget"))
    sub_questions: list[SubQuestion] = state["sub_questions"]
    findings_by_question = group_findings_with_evidence(state.get("findings", []))
    if not findings_by_question:
        raise WriterError("no sub-question found any evidence; nothing to write from")

    preferences = state.get("preferences")
    report_format = getattr(preferences, "report_format", "") if preferences else ""
    outline = await gateway.structured(
        Outline,
        writer_prompts.build_outline_messages(
            topic=state["topic"],
            sub_questions=sub_questions,
            question_ids_with_evidence=set(findings_by_question),
            report_format=report_format,
        ),
        prompt_id=writer_prompts.OUTLINE_PROMPT_ID,
        prompt_version=writer_prompts.OUTLINE_VERSION,
        tier="writer",
    )
    checked_sections = check_outline(outline.sections, sub_questions, findings_by_question)

    draft: list[Section] = []
    for outline_section in checked_sections:
        # CONCEPT: sequential-graph, decision 7. Only this section's findings
        # go into its prompt, so it cannot cite another section's evidence.
        section_findings = [
            finding
            for question_id in outline_section.sub_question_ids
            for finding in findings_by_question[question_id]
        ]
        section_draft = await gateway.structured(
            SectionDraft,
            writer_prompts.build_section_messages(outline_section.title, section_findings),
            prompt_id=writer_prompts.SECTION_PROMPT_ID,
            prompt_version=writer_prompts.SECTION_VERSION,
            tier="writer",
        )
        allowed_finding_ids = {finding.id for finding in section_findings}
        draft.append(
            Section(
                # The outline's title, not the model's: a section cannot be renamed.
                title=outline_section.title,
                text=remove_unknown_markers(section_draft.text, allowed_finding_ids),
                sub_question_ids=list(outline_section.sub_question_ids),
            )
        )
    return {"draft": draft}


def is_feedback_revision(state: Mapping[str, Any]) -> bool:
    """True when human approval rejected the draft with non-blank revision feedback."""
    return bool((state.get("feedback") or "").strip()) and bool(state.get("draft"))


def is_revision(state: Mapping[str, Any]) -> bool:
    """True when the critic has sent failed claims back: verdicts, loop not ended, work to do."""
    claim_verdicts: list[ClaimVerdict] = state.get("claim_verdicts", [])
    return (
        bool(claim_verdicts)
        and not state.get("loop_stop_reason")
        and any(verdict.needs_revision for verdict in claim_verdicts)
    )


def findings_for_section(
    section: Section, findings_by_question: dict[str, list[Finding]], all_findings: list[Finding]
) -> list[Finding]:
    """The findings the section was written from: its sub-questions' (FR-WRT-03).

    A section with no recorded sub-questions (none in this project's runs,
    which record them from Phase 5) falls back to the findings its markers cite.
    """
    if section.sub_question_ids:
        return [
            finding
            for question_id in section.sub_question_ids
            for finding in findings_by_question.get(question_id, [])
        ]
    cited_ids = {
        cited_id.strip()
        for marker_match in MARKER_PATTERN.finditer(section.text)
        for cited_id in marker_match.group(1).split(",")
    }
    return [finding for finding in all_findings if finding.id in cited_ids and finding.found]


def count_untouched_pieces_changed(
    original_text: str, revised_text: str, failed_finding_ids: set[str]
) -> int:
    """How many cited pieces that did not fail are no longer in the revised text, word for word.

    A piece is the text up to and including one marker. One whose ids are
    all outside the failed claims' should come back unchanged; a count above
    zero is logged, as P-05 is told not to change them.
    """
    changed_count = 0
    position = 0
    for marker_match in MARKER_PATTERN.finditer(original_text):
        piece = original_text[position : marker_match.end()].strip()
        position = marker_match.end()
        cited_ids = {cited_id.strip() for cited_id in marker_match.group(1).split(",")}
        if piece and not cited_ids & failed_finding_ids and piece not in revised_text:
            changed_count += 1
    return changed_count


async def revise_sections(
    state: Mapping[str, Any], gateway: ModelGateway
) -> dict[str, list[Section]]:
    """P-05 for each section with claims that need revision; every other section as it was."""
    claim_verdicts: list[ClaimVerdict] = state["claim_verdicts"]
    all_findings: list[Finding] = state.get("findings", [])
    findings_by_question = group_findings_with_evidence(all_findings)

    revised_draft: list[Section] = []
    for section in state["draft"]:
        failed_verdicts = [
            verdict
            for verdict in claim_verdicts
            if verdict.section == section.title and verdict.needs_revision
        ]
        if not failed_verdicts:
            revised_draft.append(section)
            continue
        section_findings = findings_for_section(section, findings_by_question, all_findings)
        section_draft = await gateway.structured(
            SectionDraft,
            writer_prompts.build_revise_messages(
                section.title, section.text, failed_verdicts, section_findings
            ),
            prompt_id=writer_prompts.REVISE_PROMPT_ID,
            prompt_version=writer_prompts.REVISE_VERSION,
            tier="writer",
        )
        revised_text = remove_unknown_markers(
            section_draft.text, {finding.id for finding in section_findings}
        )
        failed_finding_ids = {
            verdict.finding_id for verdict in failed_verdicts if verdict.finding_id
        }
        changed_count = count_untouched_pieces_changed(
            section.text, revised_text, failed_finding_ids
        )
        if changed_count:
            logger.warning(
                "P-05 changed %d sentences of %r that did not fail", changed_count, section.title
            )
        # The title and sub-questions stay the section's own: a revision cannot rename it.
        revised_draft.append(section.model_copy(update={"text": revised_text}))
    return {"draft": revised_draft}


async def revise_with_feedback(
    state: Mapping[str, Any], gateway: ModelGateway
) -> dict[str, Any]:
    """P-06 for each drafted section with human rejection feedback; clear feedback once consumed."""
    feedback = str(state["feedback"]).strip()
    draft: list[Section] = state["draft"]
    fit_budget_to_step(feedback_revision_requests(len(draft)), "human feedback revision (P-06)")
    all_findings: list[Finding] = state.get("findings", [])
    findings_by_question = group_findings_with_evidence(all_findings)

    revised_draft: list[Section] = []
    for section in draft:
        section_findings = findings_for_section(section, findings_by_question, all_findings)
        section_draft = await gateway.structured(
            SectionDraft,
            writer_prompts.build_feedback_messages(
                section.title, feedback, section.text, section_findings
            ),
            prompt_id=writer_prompts.FEEDBACK_PROMPT_ID,
            prompt_version=writer_prompts.FEEDBACK_VERSION,
            tier="writer",
        )
        revised_text = remove_unknown_markers(
            section_draft.text, {finding.id for finding in section_findings}
        )
        # The title and sub-questions stay the section's own: feedback cannot rename it.
        revised_draft.append(section.model_copy(update={"text": revised_text}))
    return {"draft": revised_draft, "feedback": ""}


def group_findings_with_evidence(findings: list[Finding]) -> dict[str, list[Finding]]:
    """Findings that found something, grouped by sub-question id, in order."""
    findings_by_question: dict[str, list[Finding]] = defaultdict(list)
    for finding in findings:
        if finding.found:
            findings_by_question[finding.sub_question_id].append(finding)
    return dict(findings_by_question)


def check_outline(
    outline_sections: list[OutlineSection],
    sub_questions: list[SubQuestion],
    findings_by_question: dict[str, list[Finding]],
) -> list[OutlineSection]:
    """Enforce in code what P-03 only asks for.

    1. Ids that are not sub-questions with evidence are removed from a section,
       and an id listed twice in one section is kept once.
    2. A section left with no ids is dropped: it has nothing to cite.
    3. At most one section per sub-question: the run's budget (D-58) allows
       1 + len(sub_questions) writer calls. Sections past that are dropped.
    4. A sub-question with evidence that no section covers gets its own
       section at the end, titled with its question; with no room left, it
       joins the last section.

    Rules 1 and 3 came from the outside test review at the Phase 4 close
    (F-3): a preferred format with more sections than sub-questions ran out
    of budget at the last section call, after all the research was done.
    """
    max_sections = len(sub_questions)
    checked_sections: list[OutlineSection] = []
    for outline_section in outline_sections:
        kept_ids = list(
            dict.fromkeys(
                question_id
                for question_id in outline_section.sub_question_ids
                if question_id in findings_by_question
            )
        )
        removed_ids = sorted(set(outline_section.sub_question_ids) - set(kept_ids))
        if removed_ids or len(kept_ids) < len(outline_section.sub_question_ids):
            logger.warning(
                "outline section %r: removed ids %s, duplicates kept once",
                outline_section.title,
                removed_ids,
            )
        if kept_ids:
            checked_sections.append(
                outline_section.model_copy(update={"sub_question_ids": kept_ids})
            )
    if len(checked_sections) > max_sections:
        logger.warning(
            "outline has %d sections; keeping the first %d, one per sub-question",
            len(checked_sections),
            max_sections,
        )
        checked_sections = checked_sections[:max_sections]

    covered_ids = {
        question_id for section in checked_sections for question_id in section.sub_question_ids
    }
    for sub_question in sub_questions:
        if sub_question.id in findings_by_question and sub_question.id not in covered_ids:
            if len(checked_sections) < max_sections:
                logger.warning("outline missed %s; adding a section for it", sub_question.id)
                checked_sections.append(
                    OutlineSection(title=sub_question.text, sub_question_ids=[sub_question.id])
                )
            else:
                logger.warning("outline missed %s; adding it to the last section", sub_question.id)
                last_section = checked_sections[-1]
                checked_sections[-1] = last_section.model_copy(
                    update={"sub_question_ids": [*last_section.sub_question_ids, sub_question.id]}
                )
    return with_unique_titles(checked_sections)


def with_unique_titles(sections: list[OutlineSection]) -> list[OutlineSection]:
    """Disambiguate repeated titles so critic and report match each section uniquely (F-1)."""
    seen_titles: set[str] = set()
    unique_sections: list[OutlineSection] = []
    for section in sections:
        candidate = section.title
        suffix = 2
        while candidate in seen_titles:
            candidate = f"{section.title} ({suffix})"
            suffix += 1
        seen_titles.add(candidate)
        unique_sections.append(
            section
            if candidate == section.title
            else section.model_copy(update={"title": candidate})
        )
    return unique_sections


# Bracketed citation variants including semicolon lists, Unicode hyphens, and CJK brackets (F-20).
ANY_CITATION_BRACKET_PATTERN = re.compile(
    r"\s?(?:\[|\u3010)([^\]\u3011]+?)(?:\]|\u3011)"
)
CITATION_ID_PART = re.compile(r"^[A-Za-z0-9]+[-–—\u2010-\u2015\u2212][A-Za-z0-9-]+$")
FINDING_DASH_NORMALISER = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)


def remove_unknown_markers(section_text: str, allowed_finding_ids: set[str]) -> str:
    """Keep only ids that name a finding in this section's prompt.

    Every id inside a marker is checked, including semicolon/comma lists,
    non-breaking/Unicode hyphens, and CJK brackets (F-20). Unknown ids are
    dropped; a marker left with no ids is removed.
    """
    removed_ids: list[str] = []
    multi_id_marker_count = 0

    def keep_known_ids(marker_match: re.Match[str]) -> str:
        nonlocal multi_id_marker_count
        raw_parts = [
            part.strip() for part in re.split(r"[,;]", marker_match.group(1)) if part.strip()
        ]
        normalised_parts = [part.translate(FINDING_DASH_NORMALISER) for part in raw_parts]
        if not normalised_parts or not any(
            CITATION_ID_PART.match(part) for part in normalised_parts
        ):
            return marker_match.group(0)
        if len(normalised_parts) > 1:
            multi_id_marker_count += 1
        known_ids = [cited_id for cited_id in normalised_parts if cited_id in allowed_finding_ids]
        removed_ids.extend(
            cited_id for cited_id in normalised_parts if cited_id not in allowed_finding_ids
        )
        if not known_ids:
            return ""
        leading_space = " " if marker_match.group(0).startswith((" ", "\n", "\t")) else ""
        return f"{leading_space}[{', '.join(known_ids)}]"

    checked_text = ANY_CITATION_BRACKET_PATTERN.sub(keep_known_ids, section_text)
    if removed_ids:
        logger.warning("removed unknown markers: %s", removed_ids)
    if multi_id_marker_count:
        # Allowed, but against P-04's one-id rule; counted for prompt tuning.
        logger.info("markers citing more than one finding: %d", multi_id_marker_count)
    return checked_text
