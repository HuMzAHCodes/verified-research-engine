"""The web researcher: checked web evidence for one sub-question, through MCP only.

CONCEPT: parallel-fan-out. From Phase 3 there is one web_researcher branch per
web sub-question, all running at the same time (D-42). build_graph starts them
with one Send each; a branch receives a WebResearchTask, one sub-question and
nothing else, and returns only that sub-question's findings. The reducers on
RunState append the branches' results in the order of the Send list.

CONCEPT: tools-through-mcp. The graph reaches the web only through the toolbox
(D-37). For its sub-question a branch:

1. searches through the toolbox (search-mcp, never a search library),
2. reads every result at the same time and keeps the first three readable
   pages, in search-rank order (D-38),
3. hands the pages to extract_web_findings: one P-02 call, then the checks in
   code that keep only passages copied word for word (verbatim-extraction).

Failures are split by kind (mcp-client, decision 6): a page or a search that
fails is skipped and logged, and the sub-question can still end with a "no
evidence" finding; SearchServerUnavailable is not caught, so a dead server
stops the run, and LangGraph cancels the other branches at once. The D-40
rule ("every search failed means the web cannot be reached") needs every
branch's result, so it lives in research_check_node, which runs once after
all branches (parallel-fan-out, decision 3).

Search hits that are one page under two addresses, differing only in
tracking parameters, are read once (Phase 4, concept subgraph-wrapper, the
live run: the same article came back plain and with "?fr=sycsrp_catchall",
and became two findings, Q4-F1 and Q4-F2). Only known tracking parameters
are ignored: other query strings can choose the page, so they are kept.

The toolbox and the gateway are injected by build_graph (D-25), so tests pass
FakeToolbox and ScriptedModel.
"""

import asyncio
import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from graph.extraction import extract_web_findings
from graph.llm import ModelGateway, restore_planned_budget
from graph.mcp_client import SearchHit, Toolbox, ToolCallError, WebPage
from graph.state import Finding, SubQuestion, WebResearchTask, normalise_source_domain

logger = logging.getLogger(__name__)

SEARCH_RESULTS_PER_QUESTION = 5
PAGES_PER_QUESTION = 3

# Query parameters that only say where a click came from; the page is the same
# with or without them. A list, not "drop every query string": on some sites
# the query chooses the article (?id=123), so unknown parameters are kept.
TRACKING_PARAMETERS = frozenset(
    {
        "fr",  # Yahoo search, seen in Phase 4: ?fr=sycsrp_catchall
        "fbclid",
        "gclid",
        "msclkid",
        "guccounter",
        "guce_referrer",
        "guce_referrer_sig",
        "ncid",
        "tsrc",
        "yptr",
        "mc_cid",
        "mc_eid",
        "ref_src",
        "soc_src",
        "soc_trk",
    }
)
TRACKING_PARAMETER_PREFIXES = ("utm_",)

# Routes that send a sub-question to the web. "both" also goes to the document
# researcher from Phase 4; "document" alone does not search the web.
WEB_ROUTES = frozenset({"web", "both"})


class WebResearchFailed(RuntimeError):
    """Every web search failed: the network or the search provider is down."""


@dataclass(frozen=True)
class SubQuestionResearch:
    """What researching one sub-question produced, and whether its search failed."""

    findings: list[Finding]
    search_error: str | None = None


async def web_researcher_node(
    task: WebResearchTask,
    *,
    gateway: ModelGateway,
    toolbox: Toolbox,
) -> dict[str, list[Any]]:
    """Research one sub-question: one parallel branch.

    CONCEPT: parallel-fan-out, decision 2. The branch reuses the Phase 2 work
    unchanged (research_sub_question). It returns only its own findings and,
    if its search failed, one line saying why; the reducers append both.
    """
    sub_question = task["sub_question"]
    restore_planned_budget(task.get("planned_budget"))
    research = await research_sub_question(
        sub_question,
        gateway,
        toolbox,
        trusted_sources=task.get("trusted_sources", ()),
        blocked_sources=task.get("blocked_sources", ()),
    )
    search_failures = (
        [f"{sub_question.id}: {research.search_error}"] if research.search_error is not None else []
    )
    return {"findings": research.findings, "search_failures": search_failures}


def research_check_node(state: Mapping[str, Any]) -> dict[str, Any]:
    """Stop the run if every web search failed; otherwise change nothing.

    CONCEPT: parallel-fan-out, decision 3, and D-40. One failed search costs
    one sub-question. Every search failing means the web cannot be reached at
    all, and a brief written from no evidence must not look like a result.
    The node runs once, after every branch, so it is the first place that sees
    all the searches. It makes no model call and no tool call.
    """
    web_question_count = sum(
        1 for sub_question in state.get("sub_questions", []) if sub_question.route in WEB_ROUTES
    )
    search_failures: list[str] = state.get("search_failures", [])
    # With no web sub-question there was no search to fail (decision 7).
    if web_question_count and len(search_failures) == web_question_count:
        raise WebResearchFailed(
            f"every web search failed ({len(search_failures)} of {web_question_count}); "
            f"check the network and the search provider. Last error: {search_failures[-1]}"
        )
    return {}


def is_tracking_parameter(parameter_name: str) -> bool:
    lowered_name = parameter_name.lower()
    return lowered_name in TRACKING_PARAMETERS or lowered_name.startswith(
        TRACKING_PARAMETER_PREFIXES
    )


def page_identity(url: str) -> str:
    """The address of a page with what does not change the page left out.

    Scheme and host in lower case, no fragment, no trailing slash on a path,
    tracking parameters dropped, the other parameters kept in sorted order.
    Used only to compare hits; the page is still read at the address given.
    """
    parts = urlsplit(url.strip())
    kept_parameters = sorted(
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if not is_tracking_parameter(name)
    )
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, urlencode(kept_parameters), "")
    )


def unique_hits(sub_question: SubQuestion, hits: list[SearchHit]) -> list[SearchHit]:
    """The hits with each page once, keeping the first, in search-rank order."""
    kept_hits: list[SearchHit] = []
    seen_pages: set[str] = set()
    for hit in hits:
        try:
            identity = page_identity(hit.url)
        except ValueError:
            logger.info("%s: skipped malformed URL %r", sub_question.id, hit.url)
            continue
        if identity in seen_pages:
            logger.info(
                "%s: skipped %s (the same page as an earlier hit)", sub_question.id, hit.url
            )
            continue
        seen_pages.add(identity)
        kept_hits.append(hit)
    return kept_hits


def host_of_url(url: str) -> str:
    """Bare lowercase host (no leading www.) for domain preference matching (D-113)."""
    try:
        hostname = urlsplit(url.strip()).hostname or ""
    except ValueError:
        return ""
    return normalise_source_domain(hostname)


def matching_domain(host: str, rules: Iterable[str]) -> str | None:
    """Return the first matching domain rule (exact or subdomain), or None."""
    if not host:
        return None
    for rule in rules:
        if host == rule or host.endswith(f".{rule}"):
            return rule
    return None


def apply_source_preferences(
    sub_question: SubQuestion,
    hits: list[SearchHit],
    *,
    trusted_sources: Iterable[str] = (),
    blocked_sources: Iterable[str] = (),
) -> list[SearchHit]:
    """Drop blocked domains before fetch and stable-sort trusted domains first (D-113)."""
    blocked_rules = tuple(
        domain for item in blocked_sources if (domain := normalise_source_domain(item))
    )
    trusted_rules = tuple(
        domain for item in trusted_sources if (domain := normalise_source_domain(item))
    )
    allowed_hits: list[SearchHit] = []
    for hit in hits:
        matched_blocked = matching_domain(host_of_url(hit.url), blocked_rules)
        if matched_blocked is not None:
            logger.info(
                "%s: skipped %s (blocked source %s)", sub_question.id, hit.url, matched_blocked
            )
            continue
        allowed_hits.append(hit)
    if not trusted_rules:
        return allowed_hits
    return sorted(
        allowed_hits,
        key=lambda hit: matching_domain(host_of_url(hit.url), trusted_rules) is None,
    )


async def research_sub_question(
    sub_question: SubQuestion,
    gateway: ModelGateway,
    toolbox: Toolbox,
    *,
    trusted_sources: Iterable[str] = (),
    blocked_sources: Iterable[str] = (),
) -> SubQuestionResearch:
    """Search, read, extract: the checked findings for one sub-question.

    CONCEPT: parallel-fan-out, measured. A branch takes as long as its search,
    plus its slowest page read, plus its P-02 call; one log line gives the three
    times, so a slow branch shows which part was slow.
    """
    search_error: str | None = None
    started_at = time.perf_counter()
    try:
        hits = await toolbox.search(sub_question.text, max_results=SEARCH_RESULTS_PER_QUESTION)
    except ToolCallError as error:
        # One failed search costs this sub-question, not the brief.
        logger.info("%s: search failed (%s)", sub_question.id, error)
        search_error = str(error)
        hits = []
    hits = unique_hits(sub_question, hits)
    hits = apply_source_preferences(
        sub_question, hits, trusted_sources=trusted_sources, blocked_sources=blocked_sources
    )
    searched_at = time.perf_counter()
    pages = await read_pages(sub_question, hits, toolbox, blocked_sources=blocked_sources)
    read_at = time.perf_counter()
    # With no pages, extraction returns one found=False finding and makes no call.
    extraction = await extract_web_findings(gateway, sub_question, pages)
    logger.info(
        "%s: timing: search %.1f s, page reads %.1f s (%d of %d kept), extraction %.1f s",
        sub_question.id,
        searched_at - started_at,
        read_at - searched_at,
        len(pages),
        len(hits),
        time.perf_counter() - read_at,
    )
    return SubQuestionResearch(findings=extraction.findings, search_error=search_error)


async def read_pages(
    sub_question: SubQuestion,
    hits: list[SearchHit],
    toolbox: Toolbox,
    *,
    blocked_sources: Iterable[str] = (),
) -> list[WebPage]:
    """Read every hit at once and keep the first readable ones, in rank order (D-38).

    CONCEPT: tools-through-mcp, open choice. The reads run at the same time on
    the one MCP connection, so this takes about as long as the slowest page.
    Keeping search-rank order, not the order the reads finish, gives the same
    pages a one-at-a-time loop would, whatever the network timing.
    """
    blocked_rules = tuple(
        domain for item in blocked_sources if (domain := normalise_source_domain(item))
    )
    read_outcomes = await asyncio.gather(
        *(toolbox.fetch(hit.url) for hit in hits), return_exceptions=True
    )
    readable_pages: list[WebPage] = []
    seen_final_pages: set[str] = set()
    for hit, outcome in zip(hits, read_outcomes, strict=True):
        if isinstance(outcome, ToolCallError):
            logger.info("%s: skipped %s (%s)", sub_question.id, hit.url, outcome)
            continue
        if isinstance(outcome, BaseException):
            # SearchServerUnavailable, or a bug: never swallowed.
            raise outcome
        matched_blocked = matching_domain(host_of_url(outcome.url), blocked_rules)
        if matched_blocked is not None:
            logger.info(
                "%s: skipped %s (redirected to blocked source %s)",
                sub_question.id,
                hit.url,
                matched_blocked,
            )
            continue
        try:
            final_identity = page_identity(outcome.url)
        except ValueError:
            final_identity = outcome.url.strip()
        if final_identity in seen_final_pages:
            logger.info(
                "%s: skipped %s (redirected to already fetched %s)",
                sub_question.id,
                hit.url,
                outcome.url,
            )
            continue
        seen_final_pages.add(final_identity)
        readable_pages.append(outcome)
    return readable_pages[:PAGES_PER_QUESTION]
