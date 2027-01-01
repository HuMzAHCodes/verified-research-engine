"""Run state: what a research run keeps from one node to the next.

CONCEPT: sequential-graph. LangGraph keeps one state object per run. Every
node receives the whole state and returns only the fields it changed;
LangGraph merges that partial update into the state. How a field is merged
is decided by its reducer: without one, the new value replaces the old.

State models are what the run holds, after code has checked them. They are
separate from the output schemas in graph/schemas.py, which are what one model
call returns. A node is the only place that converts one into the other.

Fields are added as the nodes that write them are built (DATABASE_SCHEMA.md):
phase 1 has the topic, the sub-questions, the findings, and the draft; phase 3
adds search_failures, and WebResearchTask, the input of one parallel branch;
phase 4 adds DocumentResearchTask, the input of one document branch; phase 5
adds the critic's ClaimVerdict and Conflict, and claim_verdicts, conflicts,
revise_count, and loop_stop_reason (concept capped-revise-loop).
"""

import operator
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator
from typing_extensions import TypedDict

# Where a sub-question is researched. Shared by the planner's schema and the
# run state, so the allowed values are written down once.
Route = Literal["document", "web", "both"]
# A claim's verdict, as citation-checker-mcp gives it (shared/claim_check.py).
Verdict = Literal["supported", "partially_supported", "unsupported"]
# Why the revise loop ended; empty while it may go on (D-79, D-83).
LoopStopReason = Literal["", "all_supported", "cap_reached", "no_progress", "budget"]


MAX_REPORT_FORMAT_CHARS = 2_000


def normalise_source_domain(raw_source: str, *, strict: bool = False) -> str:
    """Turn a user-entered domain or URL into lowercase bare ASCII host without leading www."""
    value = raw_source.strip()
    if not value:
        return ""
    if any(character.isspace() for character in value):
        if strict:
            raise ValueError(f"invalid source domain {raw_source!r}: whitespace is not allowed")
        return ""
    candidate = value if "://" in value or value.startswith("//") else f"//{value}"
    try:
        host = urlsplit(candidate).hostname or ""
    except ValueError as error:
        if strict:
            raise ValueError(f"invalid source domain {raw_source!r}: {error}") from error
        return ""
    host = host.lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    if not host or "*" in host:
        if strict:
            raise ValueError(f"invalid source domain {raw_source!r}")
        return ""
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError as error:
        if strict:
            raise ValueError(f"invalid source domain {raw_source!r}: {error}") from error
        return ""


class Preferences(BaseModel):
    """Long-term user preferences loaded once at run start (D-111, DATABASE_SCHEMA.md)."""

    report_format: str = ""
    trusted_sources: list[str] = Field(default_factory=list)
    blocked_sources: list[str] = Field(default_factory=list)
    updated_at: str = ""

    @field_validator("report_format")
    @classmethod
    def validate_report_format(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) > MAX_REPORT_FORMAT_CHARS:
            raise ValueError(f"report_format must be at most {MAX_REPORT_FORMAT_CHARS} characters")
        return stripped

    @field_validator("trusted_sources", "blocked_sources")
    @classmethod
    def normalise_domains(cls, values: list[str]) -> list[str]:
        normalised = [normalise_source_domain(item, strict=True) for item in values]
        return list(dict.fromkeys(domain for domain in normalised if domain))


class SubQuestion(BaseModel):
    """One sub-question as the run keeps it: checked, with an id from code."""

    id: str
    text: str
    route: Route


class Finding(BaseModel):
    """One piece of evidence for one sub-question.

    The id is numbered within its sub-question (Q2-F1, Q2-F2), so researchers
    running in parallel (phase 3) never need a shared counter. found=False
    records that a sub-question was searched and nothing came back.
    """

    id: str
    sub_question_id: str
    found: bool
    source_type: Literal["document", "web"]
    locator: str = ""  # the url for web findings; file and page for documents
    title: str = ""  # the page or document title, shown to the writer
    passage: str = ""  # the source text, cut to VRE_PASSAGE_MAX_CHARS
    answer: str = ""  # a one-sentence answer; written by P-02 (phase 2)


class Section(BaseModel):
    """One section of the draft brief.

    sub_question_ids are the sub-questions the outline gave the section
    (P-03), kept so a revision (P-05) sees exactly the findings the section
    was written from (FR-WRT-03; capped-revise-loop, decided while building).
    """

    title: str
    text: str
    sub_question_ids: list[str] = []


class ClaimVerdict(BaseModel):
    """One claim of the draft and what the critic found for it.

    CONCEPT: capped-revise-loop (D-77, D-78, D-80, D-84). The claim id (C1,
    C2) is given by code in draft order and renumbered every round. The
    finding id comes from the cited unit the claim was split from, never
    from a model; for a unit citing two findings it is the first, and the
    reason names the other. unverified marks a claim that will reach the
    brief without passing: its check failed, or it still failed when the
    loop ended. It is labelled there, never removed.

    The rules a model cannot be trusted to keep are checked here, so no node
    can put a contradictory verdict into the run (DATABASE_SCHEMA.md, "Rules
    the models cannot express").
    """

    claim_id: str
    section: str
    text: str
    finding_id: str | None = None
    # The cited unit the claim was split from, so the brief can label it in
    # place (D-86); None for an uncited sentence, which is labelled by its text.
    unit_number: int | None = None
    verdict: Verdict
    quote: str = ""
    reason: str = ""
    unverified: bool = False

    @model_validator(mode="after")
    def verdict_fits_its_evidence(self) -> "ClaimVerdict":
        # A supported verdict rests on a quote from the passage (FR-VER-03).
        if self.verdict == "supported" and not self.quote.strip():
            raise ValueError(f"{self.claim_id}: a supported verdict needs its quote")
        # A claim with no citation fails without a check (FR-VER-04).
        if self.finding_id is None and self.verdict != "unsupported":
            raise ValueError(f"{self.claim_id}: a claim with no finding must be unsupported")
        # Only a claim that did not pass can be labelled unverified (FR-VER-07).
        if self.unverified and self.verdict == "supported":
            raise ValueError(f"{self.claim_id}: a supported claim cannot be unverified")
        return self

    @property
    def passed(self) -> bool:
        """True only for a supported claim; partially_supported fails (PROMPTS.md, P-08)."""
        return self.verdict == "supported"

    @property
    def needs_revision(self) -> bool:
        """Failed, and something the writer can fix: not already unverified (D-80, D-83).

        The critic and the writer both decide by this, so the sections the
        writer revises are exactly the sections the critic checks next.
        """
        return not self.passed and not self.unverified


class Conflict(BaseModel):
    """A document finding and a web finding on one sub-question that cannot both be true.

    CONCEPT: capped-revise-loop, decision 9 (D-85). Found by P-09 in round 0;
    code keeps it only if it names one document finding and one web finding
    from that sub-question, and gives it its id.
    """

    id: str
    sub_question_id: str
    document_finding_id: str
    web_finding_id: str
    note: str


class Approval(BaseModel):
    """The reviewer's decision at the human approval gate (DATABASE_SCHEMA.md, D-14).

    CONCEPT: interrupt-and-resume. Feedback lives once in RunState.feedback so
    it is never duplicated here.
    """

    decision: Literal["approved", "rejected"]
    reviewer_name: str


class RunState(TypedDict, total=False):
    """Everything one research run holds.

    total=False: a field is absent until the node that writes it has run.
    """

    topic: str
    document_ids: list[str]
    preferences: Preferences
    sub_questions: list[SubQuestion]
    # CONCEPT: sequential-graph, reducer. operator.add appends each node's
    # list to the existing one instead of replacing it. A node must therefore
    # return only new findings, never the whole list again, or every finding
    # would be doubled.
    # CONCEPT: parallel-fan-out. Several web_researcher branches write this
    # field in the same step. With the reducer their lists are appended, in the
    # order of the Send list (the planner's order), whatever order the branches
    # finish in; without one, LangGraph would refuse two values in one step.
    findings: Annotated[list[Finding], operator.add]
    # CONCEPT: parallel-fan-out, decision 3. Why a sub-question's search
    # failed, one line each ("Q3: search timed out after 15 s"). Each branch
    # sees only its own search, so the D-40 check ("every search failed")
    # runs after all of them, in research_check, by counting these lines.
    search_failures: Annotated[list[str], operator.add]
    draft: list[Section]
    # CONCEPT: capped-revise-loop. No reducer on these four: each is replaced
    # by what the critic returns. claim_verdicts holds every claim of the
    # current draft each round, the verdicts of sections not revised carried
    # into the new list (D-83); conflicts is set in round 0 only (D-85).
    claim_verdicts: list[ClaimVerdict]
    conflicts: list[Conflict] | None
    # Revision rounds so far: raised by one each time the critic sends failed
    # claims back to the writer; capped by MAX_CLAIM_REVISIONS (FR-VER-06).
    revise_count: int
    loop_stop_reason: LoopStopReason
    planned_budget: int
    # CONCEPT: interrupt-and-resume (D-13, D-14, D-96 to D-99). Written at the
    # approval gate and finalize; none carry a reducer, so each update replaces.
    approval: Approval | None
    feedback: str
    final_report: str


class WebResearchTask(TypedDict, total=False):
    """What one web_researcher branch receives: one sub-question, nothing else.

    CONCEPT: parallel-fan-out. A Send carries its own input to the node it
    starts, instead of the whole run state. Giving a branch only its
    sub-question means it cannot read or depend on another branch's work,
    which is what makes running them at the same time safe.
    """

    sub_question: SubQuestion
    planned_budget: int | None
    trusted_sources: list[str]
    blocked_sources: list[str]


class DocumentResearchTask(TypedDict, total=False):
    """What one document_researcher branch receives (concept subgraph-wrapper, decision 4).

    The sub-question and the run's document ids, nothing else: like a web
    branch, it cannot read another branch's work. The ids are carried here,
    not read from the run state, because a branch started by Send sees only
    its own input.
    """

    sub_question: SubQuestion
    document_ids: list[str]
    planned_budget: int | None
