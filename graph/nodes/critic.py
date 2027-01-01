"""The critic node: one round of the capped revise loop.

CONCEPT: capped-revise-loop (D-77 to D-86). Each visit is one round. Round 0
checks the whole draft; a later round checks only the sections the writer has
just revised, and the other sections keep their verdicts (D-83). A round:

1. Cut each section to check into cited units (graph/cited_units.py). Its
   uncited sentences fail as "no citation" with no call (FR-VER-04).
2. Refit the run's budget to this round's model calls (D-79), then split each
   section's units into claims with P-07 v2, at most `concurrency` calls in
   flight (D-82). The schema is built per section so a unit number outside
   1..units fails validation and gets the one schema retry (G-8); a unit that
   comes back with no claim becomes one claim of its whole text, so no cited
   sentence escapes the check.
3. Refit the budget to the checks and check every claim once
   (graph/claim_checks.py). In round 0, P-09 looks for conflicts alongside
   the checks (D-85).
4. Put the verdicts in draft order and number them C1, C2 (D-78).
5. Decide whether the loop goes on. It ends when nothing is left that a
   revision could fix ("all_supported"), when revise_count has reached the
   cap (FR-VER-06), when the revised sections fail at least as many claims as
   before ("no_progress"), or when the next round's worst case does not fit
   under the budget's ceiling ("budget"). When it ends, every claim still
   failing is marked unverified and stays in the brief, labelled (D-84).
   When it goes on, revise_count rises by one and the budget is refitted so
   the writer's P-05 calls have room.

The edge that sends the run back to the writer is route_after_critic, in the
next concept (conditional-routing); this node only reports what it decided.

Requirements: FR-VER-01, FR-VER-02, FR-VER-04 to FR-VER-08.
"""

import asyncio
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import Field, create_model

from graph.cited_units import CitedUnit, CutSection, cut_into_units, uncited_sentences_in
from graph.claim_checks import (
    CheckOutcome,
    ClaimCheckerLike,
    ClaimToCheck,
    CriticError,
    check_claims,
)
from graph.llm import ModelCallError, ModelGateway
from graph.prompts import critic as critic_prompts
from graph.run_budget import (
    critic_check_requests,
    critic_round_zero_requests,
    fit_budget_to_critic_step,
    revision_round_fits,
    revision_round_requests,
)
from graph.schemas import Claim, ClaimList, ConflictList
from graph.state import ClaimVerdict, Conflict, Finding, LoopStopReason, Section, SubQuestion

logger = logging.getLogger(__name__)

NO_CITATION_REASON = "no citation"
BUDGET_REACHED_REASON = "the budget ceiling was reached before this claim could be checked"


@dataclass(frozen=True)
class SplitClaim:
    """One claim P-07 found, with the cited unit it came from."""

    section_title: str
    text: str
    unit: CitedUnit


def claim_list_schema(unit_count: int) -> type[ClaimList]:
    """ClaimList with unit_number limited to 1..unit_count, for one section's P-07 call.

    The bound is part of the schema, so a number that names no unit is a
    reply that does not fit, and the gateway's one schema retry shows the
    model its mistake (PROMPTS.md, P-07). The names and descriptions stay
    those of ClaimList and Claim, which is what the model is sent.
    """
    bounded_claim = create_model(
        "Claim",
        __base__=Claim,
        __doc__=Claim.__doc__,
        unit_number=(
            int,
            Field(
                ge=1,
                le=unit_count,
                description=Claim.model_fields["unit_number"].description,
            ),
        ),
    )
    return create_model(
        "ClaimList",
        __base__=ClaimList,
        __doc__=ClaimList.__doc__,
        claims=(list[bounded_claim], ...),
    )


def sections_to_check(draft: list[Section], previous_verdicts: list[ClaimVerdict]) -> set[str]:
    """Round 0: every section. Later: the sections the writer revised (D-83).

    The writer revises exactly the sections holding a claim a revision could
    fix: failed, and not already unverified ("checker failed").
    """
    if not previous_verdicts:
        return {section.title for section in draft}
    return {verdict.section for verdict in previous_verdicts if verdict.needs_revision}


def revisable_failures(verdicts: list[ClaimVerdict]) -> list[ClaimVerdict]:
    """The failed claims a revision could fix; checker failures are not among them (D-80)."""
    return [verdict for verdict in verdicts if verdict.needs_revision]


def conflict_questions(
    sub_questions: list[SubQuestion], findings: list[Finding]
) -> list[tuple[SubQuestion, list[Finding], list[Finding]]]:
    """Each sub-question with at least one document finding and one web finding (P-09)."""
    eligible = []
    for sub_question in sub_questions:
        found_here = [
            finding
            for finding in findings
            if finding.sub_question_id == sub_question.id and finding.found
        ]
        document_findings = [finding for finding in found_here if finding.source_type == "document"]
        web_findings = [finding for finding in found_here if finding.source_type == "web"]
        if document_findings and web_findings:
            eligible.append((sub_question, document_findings, web_findings))
    return eligible


def sentence_omitted_by_claims(sentence: str, unit_claims: list[str]) -> bool:
    """True when a sentence in a multi-sentence unit lacks substantive overlap (F-14)."""
    sentence_words = set(re.findall(r"[a-z0-9]{3,}", sentence.lower()))
    if len(sentence_words) < 2:
        return False
    claim_words = {
        word
        for claim in unit_claims
        for word in re.findall(r"[a-z0-9]{3,}", claim.lower())
    }
    overlap = sentence_words & claim_words
    return not overlap or len(overlap) == 1


async def split_section(
    section_title: str, cut_section: CutSection, gateway: ModelGateway
) -> list[SplitClaim]:
    """P-07 for one section's cited units, every unit and sentence covered (F-14)."""
    claim_list = await gateway.structured(
        claim_list_schema(len(cut_section.units)),
        critic_prompts.build_claim_messages([unit.text for unit in cut_section.units]),
        prompt_id=critic_prompts.CLAIMS_PROMPT_ID,
        prompt_version=critic_prompts.CLAIMS_VERSION,
        tier="decision",
    )
    claims_by_unit: dict[int, list[str]] = {unit.number: [] for unit in cut_section.units}
    for claim in claim_list.claims:
        if claim.text.strip():
            claims_by_unit[claim.unit_number].append(claim.text.strip())

    split_claims = []
    for unit in cut_section.units:
        unit_claims = claims_by_unit[unit.number]
        if not unit_claims:
            # A cited sentence can never escape the check (PROMPTS.md, P-07).
            logger.warning(
                "P-07 gave no claim for unit %d of %r; checking it whole",
                unit.number,
                section_title,
            )
            unit_claims = [unit.text]
        else:
            unit_sentences = uncited_sentences_in(unit.text)
            if len(unit_sentences) > 1:
                for sentence in unit_sentences:
                    if sentence_omitted_by_claims(sentence, unit_claims):
                        logger.warning(
                            "P-07 omitted sentence in unit %d of %r; checking it directly",
                            unit.number,
                            section_title,
                        )
                        unit_claims.append(sentence)
        split_claims += [
            SplitClaim(section_title=section_title, text=claim_text, unit=unit)
            for claim_text in unit_claims
        ]
    return split_claims


async def find_conflicts(
    eligible_questions: list[tuple[SubQuestion, list[Finding], list[Finding]]],
    gateway: ModelGateway,
    call_slots: asyncio.Semaphore,
) -> list[Conflict]:
    """P-09 per eligible sub-question; only conflicts naming one of each kind of its findings."""

    async def conflicts_for(
        sub_question: SubQuestion, document_findings: list[Finding], web_findings: list[Finding]
    ) -> list[tuple[str, str, str, str]]:
        async with call_slots:
            conflict_list = await gateway.structured(
                ConflictList,
                critic_prompts.build_conflict_messages(
                    sub_question.text, document_findings, web_findings
                ),
                prompt_id=critic_prompts.CONFLICTS_PROMPT_ID,
                prompt_version=critic_prompts.CONFLICTS_VERSION,
                tier="decision",
            )
        document_ids = {finding.id for finding in document_findings}
        web_ids = {finding.id for finding in web_findings}
        kept: dict[tuple[str, str], str] = {}
        for item in conflict_list.conflicts:
            if item.document_finding_id in document_ids and item.web_finding_id in web_ids:
                kept.setdefault((item.document_finding_id, item.web_finding_id), item.note.strip())
            else:
                logger.warning(
                    "P-09 named ids not in its prompt for %s, dropped: %s, %s",
                    sub_question.id,
                    item.document_finding_id,
                    item.web_finding_id,
                )
        return [
            (sub_question.id, document_id, web_id, note)
            for (document_id, web_id), note in kept.items()
        ]

    async with asyncio.TaskGroup() as task_group:
        question_tasks = [
            task_group.create_task(conflicts_for(*eligible)) for eligible in eligible_questions
        ]
    found = [conflict for task in question_tasks for conflict in task.result()]
    return [
        Conflict(
            id=f"X{conflict_number}",
            sub_question_id=sub_question_id,
            document_finding_id=document_id,
            web_finding_id=web_id,
            note=note,
        )
        for conflict_number, (sub_question_id, document_id, web_id, note) in enumerate(
            found, start=1
        )
    ]


def verdict_for_claim(split_claim: SplitClaim, outcome: CheckOutcome) -> ClaimVerdict:
    """A checked claim as a verdict; a second cited finding is named in the reason (D-78)."""
    first_id, *other_ids = split_claim.unit.finding_ids
    reason = outcome.reason
    if other_ids:
        reason = f"{reason} (also cites {', '.join(other_ids)})".strip()
    return ClaimVerdict(
        claim_id="",
        section=split_claim.section_title,
        text=split_claim.text,
        finding_id=first_id,
        unit_number=split_claim.unit.number,
        verdict=outcome.verdict,
        quote=outcome.quote,
        reason=reason,
        unverified=outcome.unverified,
    )


def uncited_verdict(section_title: str, sentence: str) -> ClaimVerdict:
    """A sentence with no marker: unsupported, no call (FR-VER-04)."""
    return ClaimVerdict(
        claim_id="",
        section=section_title,
        text=sentence,
        finding_id=None,
        verdict="unsupported",
        reason=NO_CITATION_REASON,
    )


def numbered_in_draft_order(
    draft: list[Section],
    checked_indices: set[int],
    new_verdicts_by_index: dict[int, list[ClaimVerdict]],
    previous_verdicts: list[ClaimVerdict],
) -> list[ClaimVerdict]:
    """This round's verdicts and the kept ones, section by section, numbered C1 onward."""
    in_order: list[ClaimVerdict] = []
    for section_index, section in enumerate(draft):
        if section_index in checked_indices:
            in_order += new_verdicts_by_index.get(section_index, [])
        else:
            in_order += [
                verdict for verdict in previous_verdicts if verdict.section == section.title
            ]
    return [
        verdict.model_copy(update={"claim_id": f"C{claim_number}"})
        for claim_number, verdict in enumerate(in_order, start=1)
    ]


def loop_decision(
    verdicts: list[ClaimVerdict],
    previous_verdicts: list[ClaimVerdict],
    checked_titles: set[str],
    revise_count: int,
    max_revisions: int,
) -> tuple[LoopStopReason, int]:
    """Why the loop ends, or "" and the worst case of the next revision round."""
    if not verdicts:
        return "no_progress", 0
    failures = revisable_failures(verdicts)
    if not failures:
        return "all_supported", 0
    if revise_count >= max_revisions:
        return "cap_reached", 0
    if previous_verdicts:
        failed_before = sum(
            1
            for verdict in revisable_failures(previous_verdicts)
            if verdict.section in checked_titles
        )
        failed_now = sum(1 for verdict in failures if verdict.section in checked_titles)
        if failed_now >= failed_before:
            return "no_progress", 0
    failed_sections = {verdict.section for verdict in failures}
    claims_in_failed_sections = sum(1 for verdict in verdicts if verdict.section in failed_sections)
    next_round_requests = revision_round_requests(len(failed_sections), claims_in_failed_sections)
    if not revision_round_fits(next_round_requests):
        return "budget", 0
    return "", next_round_requests


async def critic_node(
    state: Mapping[str, Any],
    *,
    gateway: ModelGateway,
    checker: ClaimCheckerLike,
    concurrency: int,
    max_revisions: int,
) -> dict[str, Any]:
    """One round: split, check, find conflicts in round 0, then decide whether the loop goes on."""
    draft: list[Section] = state["draft"]
    findings: list[Finding] = state.get("findings", [])
    previous_verdicts: list[ClaimVerdict] = state.get("claim_verdicts", [])
    revise_count: int = state.get("revise_count", 0)
    # Round 0 is the first draft; round n follows the n-th revision.
    round_number = revise_count
    is_round_zero = not previous_verdicts
    findings_by_id = {finding.id: finding for finding in findings}

    checked_titles = sections_to_check(draft, previous_verdicts)
    checked_indices = [
        section_index
        for section_index, section in enumerate(draft)
        if section.title in checked_titles
    ]
    cut_sections = {
        section_index: cut_into_units(draft[section_index].text)
        for section_index in checked_indices
    }
    sections_with_units = [index for index, cut in cut_sections.items() if cut.units]
    eligible_questions = (
        conflict_questions(state.get("sub_questions", []), findings)
        if is_round_zero and state.get("conflicts") is None
        else []
    )

    fit_budget_to_critic_step(
        critic_round_zero_requests(len(sections_with_units), len(eligible_questions)),
        "the critic's P-07 and P-09 calls",
    )
    call_slots = asyncio.Semaphore(concurrency)

    async def split_with_slot(section_index: int) -> list[SplitClaim]:
        async with call_slots:
            return await split_section(
                draft[section_index].title, cut_sections[section_index], gateway
            )

    try:
        async with asyncio.TaskGroup() as task_group:
            split_tasks = {
                index: task_group.create_task(split_with_slot(index))
                for index in sections_with_units
            }
    except* (CriticError, ModelCallError) as error_group:
        first_error = error_group.exceptions[0]
        raise first_error from first_error.__cause__
    split_claims_by_index = {index: task.result() for index, task in split_tasks.items()}
    claims_to_check = [
        split_claim
        for index in sections_with_units
        for split_claim in split_claims_by_index[index]
    ]

    # P-09 runs alongside the checks (D-85), so this step's worst case holds
    # both: one request per check, and every P-09 call with its schema retry.
    # Sizing it for the checks alone left P-09's requests no room.
    check_step_requests = critic_check_requests(
        len(claims_to_check)
    ) + critic_round_zero_requests(
        sections_with_units=0, conflict_questions=len(eligible_questions)
    )
    if not revision_round_fits(check_step_requests):
        # D-93 (F-8): P-05/P-07 expanded the claim count past the ceiling (or round 0
        # itself cannot fit under budget.ceiling); end gracefully as "budget".
        budget_verdicts_by_index = {
            index: [
                verdict_for_claim(
                    split_claim,
                    CheckOutcome(
                        verdict="unsupported",
                        reason=BUDGET_REACHED_REASON,
                        unverified=True,
                    ),
                )
                for split_claim in split_claims_by_index.get(index, [])
            ]
            + [
                uncited_verdict(draft[index].title, sentence)
                for sentence in cut_section.uncited_sentences
            ]
            for index, cut_section in cut_sections.items()
        }
        verdicts = numbered_in_draft_order(
            draft, set(checked_indices), budget_verdicts_by_index, previous_verdicts
        )
        verdicts = [
            verdict if verdict.passed else verdict.model_copy(update={"unverified": True})
            for verdict in verdicts
        ]
        return {
            "claim_verdicts": verdicts,
            "revise_count": revise_count,
            "loop_stop_reason": "budget",
        }

    fit_budget_to_critic_step(check_step_requests, "the claim checks and P-09")
    try:
        async with asyncio.TaskGroup() as task_group:
            checks_task = task_group.create_task(
                check_claims(
                    [
                        ClaimToCheck(text=claim.text, finding_ids=claim.unit.finding_ids)
                        for claim in claims_to_check
                    ],
                    findings_by_id,
                    checker,
                    concurrency,
                )
            )
            conflicts_task = (
                task_group.create_task(find_conflicts(eligible_questions, gateway, call_slots))
                if eligible_questions
                else None
            )
    except* (CriticError, ModelCallError) as error_group:
        first_error = error_group.exceptions[0]
        raise first_error from first_error.__cause__
    outcomes = iter(checks_task.result())

    new_verdicts_by_index: dict[int, list[ClaimVerdict]] = {}
    for index, cut_section in cut_sections.items():
        section_verdicts = [
            verdict_for_claim(split_claim, next(outcomes))
            for split_claim in split_claims_by_index.get(index, [])
        ]
        section_verdicts += [
            uncited_verdict(draft[index].title, sentence)
            for sentence in cut_section.uncited_sentences
        ]
        new_verdicts_by_index[index] = section_verdicts

    verdicts = numbered_in_draft_order(
        draft, set(checked_indices), new_verdicts_by_index, previous_verdicts
    )
    stop_reason, next_round_requests = loop_decision(
        verdicts, previous_verdicts, checked_titles, revise_count, max_revisions
    )
    if stop_reason:
        # D-84: what still fails reaches the brief, labelled, never removed.
        verdicts = [
            verdict if verdict.passed else verdict.model_copy(update={"unverified": True})
            for verdict in verdicts
        ]
    else:
        revise_count += 1
        fit_budget_to_critic_step(next_round_requests, "the next revision round")

    logger.info(
        "critic round %d: %d claims, %d supported, %d failing; %s",
        round_number,
        len(verdicts),
        sum(verdict.passed for verdict in verdicts),
        sum(not verdict.passed for verdict in verdicts),
        f"loop ended ({stop_reason})" if stop_reason else "sending failed claims to the writer",
    )
    update: dict[str, Any] = {
        "claim_verdicts": verdicts,
        "revise_count": revise_count,
        "loop_stop_reason": stop_reason,
    }
    if is_round_zero and state.get("conflicts") is None:
        update["conflicts"] = conflicts_task.result() if conflicts_task else []
    return update
