"""Check the configured chat vendor and its limits, one tiny request per model.

CONCEPT: shared-throttle, D-55; chat-provider-setting, decision 7. Run at the
start of each phase (FREQUENT_CHECKS.md), and whenever the vendor changes:

    uv run python scripts/check_rate_limits.py

For the configured vendor (VRE_CHAT_PROVIDER), it sends one tiny request to
each chat model the tiers use (a model both tiers share is asked once),
through build_configured_chat_model, the gateway's own builder, so it checks
what a run uses. It prints whether each model answered and how long it took;
for a refusal, the HTTP status, the vendor's message, and, read the same way
as the gateway reads them (D-66, D-67), whether a daily quota is used up, the
wait the vendor asks for, and any limit headers.

Gemini sends no limit headers: its free-tier numbers are on AI Studio's rate
limit page, and a refusal names its quota. Mistral reports its limits in the
`x-ratelimit-*` headers of every reply, so for Mistral the requests go over
plain HTTP and the headers are printed, with the throttle setting at 80% of
a per-minute limit (D-43). Keys are read from `.env` through settings and are
never printed.

CONCEPT: local-embeddings (D-69). The embedding model runs on this machine,
so it has no limits to check: the script embeds one text and prints the
vector's length and the time taken. The first run on a machine includes the
model's one download (about 67 MB) into data/models/.
"""

import asyncio
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import httpx
from langchain_core.language_models import BaseChatModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.llm import (  # noqa: E402
    ModelGateway,
    build_configured_chat_model,
    daily_quota_used_up,
    rate_limit_report,
)
from settings import settings  # noqa: E402
from shared.vendor_errors import (  # noqa: E402
    RATE_LIMIT_HEADER_PREFIX,
    http_status_of,
    retry_after_seconds,
)

MISTRAL_API_URL = "https://api.mistral.ai/v1"
REQUEST_TIMEOUT_SECONDS = 30
# The throttle runs at this share of a provider's limit (D-43).
THROTTLE_SHARE_OF_LIMIT = 0.8
REQUESTS_PER_MINUTE_HEADER = "limit-req-minute"
# The question every check asks: the shortest answer any model gives.
CHECK_PROMPT = "Reply with the word OK."
# How much of a vendor's message is printed; it names the problem, never the key.
MESSAGE_CHARS = 200
# Where each vendor shows its limits when its replies carry none.
LIMITS_PAGE_BY_PROVIDER = {
    "google_genai": "Gemini sends no limit headers; its free-tier limits are on "
    "aistudio.google.com, Rate limit",
    "groq": "Groq's limits are on console.groq.com, Settings, Limits",
}


def rate_limit_headers(response_headers: Mapping[str, str]) -> dict[str, str]:
    """The reply's rate-limit headers, without their common prefix, sorted by name."""
    return {
        header_name.lower().removeprefix(RATE_LIMIT_HEADER_PREFIX): header_value
        for header_name, header_value in sorted(response_headers.items())
        if header_name.lower().startswith(RATE_LIMIT_HEADER_PREFIX)
    }


def throttle_setting(reported_limits: Mapping[str, str]) -> float | None:
    """Requests a second at 80% of the reported per-minute limit; None if none is reported."""
    per_minute = reported_limits.get(REQUESTS_PER_MINUTE_HEADER, "")
    try:
        requests_per_minute = float(per_minute)
    except ValueError:
        return None
    if requests_per_minute <= 0:
        return None
    return round(requests_per_minute / 60 * THROTTLE_SHARE_OF_LIMIT, 2)


def describe_reply(label: str, model_name: str, response: httpx.Response) -> list[str]:
    """What to print for one Mistral model: its status, its limits, and the throttle they allow."""
    reported_limits = rate_limit_headers(response.headers)
    lines = [f"{label} ({model_name}): HTTP {response.status_code}"]
    if not reported_limits:
        lines.append("  no rate-limit headers in the reply")
    lines += [f"  {name} = {value}" for name, value in reported_limits.items()]
    suggested = throttle_setting(reported_limits)
    if suggested is not None:
        lines.append(f"  80% of the per-minute limit: {suggested} requests a second")
    if response.status_code >= 400:
        # The provider's message names the problem; it never holds the key.
        lines.append(f"  provider says: {response.text[:MESSAGE_CHARS]}")
    return lines


def chat_models_to_check(chat_model: str, writer_model: str) -> list[tuple[str, str]]:
    """(label, model) for each chat model the tiers use; a shared model is asked once."""
    tiers_by_model: dict[str, list[str]] = {}
    for tier, model_name in (("decision tier", chat_model), ("writer tier", writer_model)):
        tiers_by_model.setdefault(model_name, []).append(tier)
    return [
        (f"chat, {' and '.join(tiers)}", model_name) for model_name, tiers in tiers_by_model.items()
    ]


def checks_to_run(chat_model: str, writer_model: str) -> list[tuple[str, str, dict]]:
    """Mistral's chat checks over plain HTTP, one tiny request per model: (label, path, body)."""
    return [
        (
            label,
            "/chat/completions",
            {
                "model": model_name,
                "messages": [{"role": "user", "content": CHECK_PROMPT}],
                "max_tokens": 3,
            },
        )
        for label, model_name in chat_models_to_check(chat_model, writer_model)
    ]


def run_checks(
    client: httpx.Client, api_key: str, checks: list[tuple[str, str, dict]]
) -> list[str]:
    """Send each Mistral check and describe its reply. Tests pass a fake transport."""
    authorization = {"Authorization": f"Bearer {api_key}"}
    lines: list[str] = []
    for label, path, body in checks:
        response = client.post(path, headers=authorization, json=body)
        lines += describe_reply(label, body["model"], response)
    return lines


def describe_refusal(error: BaseException) -> list[str]:
    """What a refused request says, read as the gateway reads it (D-66, D-67)."""
    status = http_status_of(error)
    lines = [f"  refused: HTTP {status}" if status is not None else "  failed: no HTTP status"]
    used_up_quota = daily_quota_used_up(error)
    if used_up_quota is not None:
        lines.append(f"  daily quota used up: {used_up_quota} (resets once a day)")
    wait_seconds = retry_after_seconds(error)
    if wait_seconds is not None:
        lines.append(f"  the vendor asks to wait {wait_seconds:g} s")
    limits_reported = rate_limit_report(error)
    if limits_reported:
        lines.append(f"  limit headers:{limits_reported}")
    lines.append(f"  vendor says: {str(error)[:MESSAGE_CHARS]}")
    return lines


def check_chat_model(chat_model: BaseChatModel, label: str, model_name: str) -> list[str]:
    """One tiny request to one chat model: whether it answered, and how fast, or why not."""
    started_at = time.perf_counter()
    try:
        reply = chat_model.invoke(CHECK_PROMPT)
    except Exception as error:
        return [f"{label} ({model_name}): refused", *describe_refusal(error)]
    elapsed_seconds = time.perf_counter() - started_at
    # .text, not .content: Gemini 3 answers in content blocks, each carrying a
    # "thought signature"; the text is what the model said.
    answer = reply.text.strip()[:MESSAGE_CHARS]
    return [f"{label} ({model_name}): answered {answer!r} in {elapsed_seconds:.1f} s"]


async def check_local_embeddings(gateway: ModelGateway) -> list[str]:
    """Embed one text with the local model: the vector's length and the time taken.

    The first run on a machine includes the model's download and load.
    """
    model_name = gateway.model_names_by_tier["embed"]
    started_at = time.perf_counter()
    try:
        (vector,) = await gateway.embed([CHECK_PROMPT], prompt_id="CHECK-EMBED")
    except Exception as error:
        return [f"embeddings ({model_name}, local): failed", f"  {str(error)[:MESSAGE_CHARS]}"]
    elapsed_seconds = time.perf_counter() - started_at
    return [
        f"embeddings ({model_name}, local): {len(vector)} numbers a vector in "
        f"{elapsed_seconds:.1f} s (no limits: it runs on this machine)"
    ]


def check_configured_vendor() -> list[str]:
    """The chat checks for VRE_CHAT_PROVIDER."""
    provider = settings.vre_chat_provider
    lines = [f"chat vendor: {provider}"]
    if provider == "mistralai":
        # Mistral's replies carry its limits as headers: read them over plain HTTP.
        mistral_checks = checks_to_run(settings.vre_chat_model, settings.vre_writer_model)
        with httpx.Client(base_url=MISTRAL_API_URL, timeout=REQUEST_TIMEOUT_SECONDS) as client:
            return lines + run_checks(
                client, settings.chat_api_key().get_secret_value(), mistral_checks
            )

    for label, model_name in chat_models_to_check(
        settings.vre_chat_model, settings.vre_writer_model
    ):
        lines += check_chat_model(build_configured_chat_model(model_name), label, model_name)
    lines.append(LIMITS_PAGE_BY_PROVIDER[provider])
    return lines


def main() -> None:
    lines = check_configured_vendor()
    lines += asyncio.run(check_local_embeddings(ModelGateway()))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
