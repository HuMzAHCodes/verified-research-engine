"""The claim check: P-08 on the model, then the quote check in code.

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

A failure raises CheckerError with a plain message; the server turns it into
an MCP tool error (D-75).
"""

import asyncio
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter

from mcp_servers.citation_checker_mcp.prompt import PROMPT_ID, build_messages
from shared.claim_check import PASSING_VERDICT, ClaimCheck
from shared.schema_repair import describe_schema_failure, repair_instruction
from shared.text_matching import occurs_in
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
        if check.quote.strip() and occurs_in(check.quote, source_text):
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
    """Checks one claim against one passage, with its own limiter and retries."""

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
        self.model_name = model_name
        self.rate_limiter = build_rate_limiter(requests_per_second)
        self.retry_wait_seconds = retry_wait_seconds
        self.rate_limit_wait_seconds = rate_limit_wait_seconds

    async def check(self, claim: str, source_text: str) -> ClaimCheck:
        """The checked verdict for one claim: P-08, its one schema retry, the quote check."""
        conversation = build_messages(claim, source_text)
        for schema_attempt in range(1, SCHEMA_ATTEMPTS + 1):
            reply = await self._send_with_retries(conversation)
            parsed_check = reply.get("parsed")
            if parsed_check is not None:
                return apply_quote_check(parsed_check, source_text)
            if schema_attempt == SCHEMA_ATTEMPTS:
                raise CheckerError(
                    f"{PROMPT_ID} ({self.model_name}): the reply did not fit ClaimCheck "
                    f"after {SCHEMA_ATTEMPTS} tries: {describe_schema_failure(reply)}"
                )
            logger.warning(
                "%s (%s): reply did not fit ClaimCheck, retrying once: %s",
                PROMPT_ID,
                self.model_name,
                describe_schema_failure(reply),
            )
            conversation = [
                *conversation,
                HumanMessage(content=repair_instruction(ClaimCheck, reply)),
            ]
        raise AssertionError("unreachable")  # the loop always returns or raises

    async def _send_with_retries(self, conversation: list[BaseMessage]) -> dict:
        """One request, retrying only failures a wait can fix (the gateway's rules, D-74)."""
        for transport_attempt in range(1, TRANSPORT_ATTEMPTS + 1):
            await self.rate_limiter.aacquire()
            try:
                return await self.structured_model.ainvoke(conversation)
            except Exception as error:
                used_up_quota = daily_quota_used_up(error)
                if used_up_quota is not None:
                    raise CheckerError(
                        f"{PROMPT_ID} ({self.model_name}): the daily quota is used up "
                        f"({used_up_quota}). It resets once a day, so a retry cannot help"
                    ) from error
                if not is_transient_error(error):
                    raise CheckerError(f"{PROMPT_ID} ({self.model_name}): {error}") from error
                if transport_attempt == TRANSPORT_ATTEMPTS:
                    raise CheckerError(
                        f"{PROMPT_ID} ({self.model_name}): failed after {TRANSPORT_ATTEMPTS} "
                        f"attempts: {error}{rate_limit_report(error)}"
                    ) from error
                wait_seconds = retry_wait_seconds(
                    error, transport_attempt, self.retry_wait_seconds, self.rate_limit_wait_seconds
                )
                logger.warning(
                    "%s (%s): transient error (attempt %d of %d), retrying in %.1f s: %s",
                    PROMPT_ID,
                    self.model_name,
                    transport_attempt,
                    TRANSPORT_ATTEMPTS,
                    wait_seconds,
                    error,
                )
                await wait_before_retry(wait_seconds)
        raise AssertionError("unreachable")  # the loop always returns or raises
