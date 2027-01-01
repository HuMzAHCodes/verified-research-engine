"""The claim check: P-08 or P-08b on the model, then the quote check in code.

CONCEPT: claim-verification (D-70, D-73 to D-75). One claim at a time:

1. P-08 asks the model for a ClaimCheck (with_structured_output), through
   this server's own limiter: 0.2 requests a second by default (D-72).
2. A refusal a wait can fix (a per-minute 429, a 5xx, a dropped connection)
   is retried up to three times, waiting what the vendor names or the D-55
   waits. A used-up daily quota, a bad key, or a bad request fails at once.
   A reply that does not fit ClaimCheck gets one more try with the problem
   shown (rule G-8). The rules for reading refusals and building the repair
   message are the gateway's own, from shared/ (D-74).
3. The quote check: a "supported" verdict needs a quote that occurs in the
   passage by P-02's rule (D-35, D-61); otherwise it becomes "unsupported",
   "quote not found in source". The checker's most damaging failure is
   approving a claim on a quote it invented, and this catches it with no
   model call.

CONCEPT: capped-revise-loop, decision 5 (D-81). check_many sends up to six
claims that cite one passage in one P-08b call, through the same limiter and
the same retries. A reply whose claim numbers are wrong (a claim skipped,
checked twice, or a number never given) counts as a reply that does not fit:
it gets the one schema retry with the mismatch shown, and fails the call if
it happens again, so no claim is ever left unchecked or given another's
verdict. The quote check then runs on each claim's own check.

A failure raises CheckerError with a plain message; the server turns it into
an MCP tool error (D-75). A used-up daily quota is named with the shared
DAILY_QUOTA_USED_UP words, which the graph's client reads to stop the run
(D-80).
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import BaseModel

from mcp_servers.citation_checker_mcp.prompt import (
    BATCH_PROMPT_ID,
    PROMPT_ID,
    build_batch_messages,
    build_messages,
)
from shared.claim_check import (
    DAILY_QUOTA_USED_UP,
    MAX_CLAIMS_PER_CHECK,
    PASSING_VERDICT,
    ClaimCheck,
    ClaimChecks,
    ClaimNumbersMismatch,
    checks_in_claim_order,
)
from shared.schema_repair import describe_schema_failure, repair_instruction
from shared.text_matching import occurs_in, quote_is_substantive
from shared.vendor_errors import (
    RATE_LIMIT_WAIT_SECONDS,
    daily_quota_used_up,
    is_transient_error,
    rate_limit_report,
    retry_wait_seconds,
)

logger = logging.getLogger(__name__)

TRANSPORT_ATTEMPTS = 3
SCHEMA_ATTEMPTS = 2
# The first wait after a transient failure that is not a 429 (shared-throttle).
RETRY_WAIT_SECONDS = 2.0
QUOTE_NOT_FOUND_REASON = "quote not found in source"

# What one structured call hands back once its reply is accepted.
AcceptedReply = TypeVar("AcceptedReply")


class CheckerError(RuntimeError):
    """A claim could not be checked: the model failed for good, or its replies never fit."""


def apply_quote_check(check: ClaimCheck, source_text: str) -> ClaimCheck:
    """The verdict after the quote check (FR-VER-03, TC-VER-03).

    A supported verdict stands only with a non-empty quote that is a
    word-for-word copy of whole words of the passage. Any other verdict keeps
    its reason and gets an empty quote, as P-08 asks: a quote is evidence of
    support, so only a supported verdict carries one.
    """
    if check.verdict == PASSING_VERDICT:
        if (
            check.quote.strip()
            and quote_is_substantive(check.quote)
            and occurs_in(check.quote, source_text)
        ):
            return check
        return ClaimCheck(verdict="unsupported", quote="", reason=QUOTE_NOT_FOUND_REASON)
    return check.model_copy(update={"quote": ""})


def build_rate_limiter(requests_per_second: float) -> InMemoryRateLimiter:
    """One request every 1/rate seconds, no bursts (as the gateway's, shared-throttle)."""
    return InMemoryRateLimiter(
        requests_per_second=requests_per_second, check_every_n_seconds=0.1, max_bucket_size=1
    )


async def wait_before_retry(wait_seconds: float) -> None:
    """Sleep before a retry; a function of its own so tests can record waits."""
    await asyncio.sleep(wait_seconds)


class ClaimChecker:
    """Checks claims against their passage, with its own limiter and retries."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        model_name: str,
        requests_per_second: float,
        retry_wait_seconds: float = RETRY_WAIT_SECONDS,
        rate_limit_wait_seconds: float = RATE_LIMIT_WAIT_SECONDS,
    ) -> None:
        self.chat_model = chat_model
        self.structured_model = chat_model.with_structured_output(ClaimCheck, include_raw=True)
        self.batch_structured_model = chat_model.with_structured_output(
            ClaimChecks, include_raw=True
        )
        self.model_name = model_name
        # One limiter for both prompts: P-08 and P-08b spend the same model's quota.
        self.rate_limiter = build_rate_limiter(requests_per_second)
        self.retry_wait_seconds = retry_wait_seconds
        self.rate_limit_wait_seconds = rate_limit_wait_seconds

    async def check(self, claim: str, source_text: str) -> ClaimCheck:
        """The checked verdict for one claim: P-08, its one schema retry, the quote check."""
        parsed_check = await self._structured_reply(
            structured_model=self.structured_model,
            schema=ClaimCheck,
            conversation=build_messages(claim, source_text),
            prompt_id=PROMPT_ID,
            accept_parsed=lambda parsed: parsed,
        )
        return apply_quote_check(parsed_check, source_text)

    async def check_many(self, claims: list[str], source_text: str) -> list[ClaimCheck]:
        """One checked verdict per claim, in claim order, from one P-08b call (D-81)."""
        if not 1 <= len(claims) <= MAX_CLAIMS_PER_CHECK:
            # The server refuses such a call before it reaches here.
            raise ValueError(f"check_many takes 1 to {MAX_CLAIMS_PER_CHECK} claims")
        ordered_checks = await self._structured_reply(
            structured_model=self.batch_structured_model,
            schema=ClaimChecks,
            conversation=build_batch_messages(claims, source_text),
            prompt_id=BATCH_PROMPT_ID,
            accept_parsed=lambda parsed: checks_in_claim_order(parsed, len(claims)),
        )
        return [apply_quote_check(check, source_text) for check in ordered_checks]

    async def _structured_reply(
        self,
        structured_model: Any,
        schema: type[BaseModel],
        conversation: list[BaseMessage],
        prompt_id: str,
        accept_parsed: Callable[[Any], AcceptedReply],
    ) -> AcceptedReply:
        """A reply that fits its schema and passes accept_parsed, with one schema retry (G-8).

        accept_parsed may raise ClaimNumbersMismatch: for P-08b a reply can fit
        ClaimChecks and still check the wrong claims, which is treated as not
        fitting, so the retry shows the model what it got wrong.
        """
        for schema_attempt in range(1, SCHEMA_ATTEMPTS + 1):
            reply = await self._send_with_retries(structured_model, conversation, prompt_id)
            parsed_reply = reply.get("parsed")
            if parsed_reply is not None:
                try:
                    return accept_parsed(parsed_reply)
                except ClaimNumbersMismatch as mismatch:
                    # The repair message reads the problem from parsing_error.
                    reply = {**reply, "parsed": None, "parsing_error": mismatch}
            if schema_attempt == SCHEMA_ATTEMPTS:
                raise CheckerError(
                    f"{prompt_id} ({self.model_name}): the reply did not fit {schema.__name__} "
                    f"after {SCHEMA_ATTEMPTS} tries: {describe_schema_failure(reply)}"
                )
            logger.warning(
                "%s (%s): reply did not fit %s, retrying once: %s",
                prompt_id,
                self.model_name,
                schema.__name__,
                describe_schema_failure(reply),
            )
            conversation = [
                *conversation,
                HumanMessage(content=repair_instruction(schema, reply)),
            ]
        raise AssertionError("unreachable")  # the loop always returns or raises

    async def _send_with_retries(
        self, structured_model: Any, conversation: list[BaseMessage], prompt_id: str
    ) -> dict:
        """One request, retrying only failures a wait can fix (the gateway's rules, D-74)."""
        for transport_attempt in range(1, TRANSPORT_ATTEMPTS + 1):
            await self.rate_limiter.aacquire()
            try:
                return await structured_model.ainvoke(conversation)
            except Exception as error:
                used_up_quota = daily_quota_used_up(error)
                if used_up_quota is not None:
                    raise CheckerError(
                        f"{prompt_id} ({self.model_name}): {DAILY_QUOTA_USED_UP} "
                        f"({used_up_quota}). It resets once a day, so a retry cannot help"
                    ) from error
                if not is_transient_error(error):
                    raise CheckerError(f"{prompt_id} ({self.model_name}): {error}") from error
                if transport_attempt == TRANSPORT_ATTEMPTS:
                    raise CheckerError(
                        f"{prompt_id} ({self.model_name}): failed after {TRANSPORT_ATTEMPTS} "
                        f"attempts: {error}{rate_limit_report(error)}"
                    ) from error
                wait_seconds = retry_wait_seconds(
                    error, transport_attempt, self.retry_wait_seconds, self.rate_limit_wait_seconds
                )
                logger.warning(
                    "%s (%s): transient error (attempt %d of %d), retrying in %.1f s: %s",
                    prompt_id,
                    self.model_name,
                    transport_attempt,
                    TRANSPORT_ATTEMPTS,
                    wait_seconds,
                    error,
                )
                await wait_before_retry(wait_seconds)
        raise AssertionError("unreachable")  # the loop always returns or raises
