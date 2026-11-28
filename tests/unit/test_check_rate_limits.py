"""The rate-limit check, without its real requests.

CONCEPT: shared-throttle, D-55. scripts/check_rate_limits.py sends real
requests, which these tests leave alone; they check how a reply's headers are
read and what is printed, with replies built here.

CONCEPT: chat-provider-setting, decision 7. For Gemini and Groq the check asks
each chat model once through the gateway's builder and describes a refusal as
the gateway reads it (D-66, D-67); here the models are scripted and the
refusals are built as each vendor's client builds them.
"""

import httpx
from langchain_core.messages import AIMessage

import scripts.check_rate_limits
from scripts.check_rate_limits import (
    chat_models_to_check,
    check_chat_model,
    check_configured_vendor,
    check_local_embeddings,
    checks_to_run,
    describe_refusal,
    describe_reply,
    rate_limit_headers,
    run_checks,
    throttle_setting,
)
from settings import settings
from tests.conftest import SCRIPTED_VECTOR_DIMENSIONS, ScriptedEmbeddings, ScriptedModel
from tests.unit.test_vendor_errors import (
    PER_DAY_QUOTA,
    gemini_per_day,
    gemini_per_minute,
    groq_refusal,
)

REQUEST = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")


def reply(status_code: int, headers: dict[str, str], text: str = "") -> httpx.Response:
    return httpx.Response(status_code, headers=headers, text=text, request=REQUEST)


def test_only_the_rate_limit_headers_are_kept_without_their_prefix():
    headers = httpx.Headers(
        {
            "X-RateLimit-Limit-Req-Minute": "60",
            "x-ratelimit-remaining-req-minute": "59",
            "content-type": "application/json",
            "x-request-id": "abc",
        }
    )

    assert rate_limit_headers(headers) == {
        "limit-req-minute": "60",
        "remaining-req-minute": "59",
    }


def test_the_throttle_setting_is_80_percent_of_the_per_minute_limit():
    assert throttle_setting({"limit-req-minute": "60"}) == 0.8
    # Phase 4's cut: 2 requests a minute.
    assert throttle_setting({"limit-req-minute": "2"}) == 0.03


def test_no_setting_without_a_usable_per_minute_limit():
    assert throttle_setting({}) is None
    assert throttle_setting({"limit-req-minute": "unlimited"}) is None
    assert throttle_setting({"limit-req-minute": "0"}) is None


def test_a_reply_is_described_with_its_limits_and_setting():
    lines = describe_reply(
        "chat, both tiers",
        "voxtral-small-2507",
        reply(
            200, {"x-ratelimit-limit-req-minute": "60", "x-ratelimit-remaining-req-minute": "58"}
        ),
    )

    assert lines == [
        "chat, both tiers (voxtral-small-2507): HTTP 200",
        "  limit-req-minute = 60",
        "  remaining-req-minute = 58",
        "  80% of the per-minute limit: 0.8 requests a second",
    ]


def test_a_refused_reply_shows_the_providers_message():
    lines = describe_reply(
        "embeddings", "mistral-embed", reply(401, {}, text='{"message": "Unauthorized"}')
    )

    assert lines == [
        "embeddings (mistral-embed): HTTP 401",
        "  no rate-limit headers in the reply",
        '  provider says: {"message": "Unauthorized"}',
    ]


def test_a_chat_model_both_tiers_share_is_asked_once():
    checks = checks_to_run("voxtral-small-2507", "voxtral-small-2507")

    assert [(label, path) for label, path, _ in checks] == [
        ("chat, decision tier and writer tier", "/chat/completions"),
    ]
    assert checks[0][2]["model"] == "voxtral-small-2507"


def test_two_chat_models_are_each_asked():
    checks = checks_to_run("model-a", "model-b")

    # No embeddings check over HTTP: they run on this machine (D-69).
    assert [label for label, _, _ in checks] == ["chat, decision tier", "chat, writer tier"]


def test_every_check_is_sent_with_the_key_and_the_key_is_never_printed():
    # Built at run time so this file holds no key-shaped string (TC-NFR-09).
    fake_key = "k" * 32
    sent_requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(200, headers={"x-ratelimit-limit-req-minute": "60"})

    with httpx.Client(
        base_url="https://api.mistral.ai/v1", transport=httpx.MockTransport(answer)
    ) as client:
        lines = run_checks(client, fake_key, checks_to_run("m", "m"))

    assert [request.url.path for request in sent_requests] == ["/v1/chat/completions"]
    assert all(
        request.headers["authorization"] == f"Bearer {fake_key}" for request in sent_requests
    )
    assert not any(fake_key in line for line in lines)
    assert "chat, decision tier and writer tier (m): HTTP 200" in lines


def test_each_chat_model_is_checked_once_whatever_tiers_share_it():
    assert chat_models_to_check("gemini-3.5-flash-lite", "gemini-3.1-flash-lite") == [
        ("chat, decision tier", "gemini-3.5-flash-lite"),
        ("chat, writer tier", "gemini-3.1-flash-lite"),
    ]
    assert chat_models_to_check("m", "m") == [("chat, decision tier and writer tier", "m")]


def test_a_model_that_answers_is_reported_with_its_answer_and_time():
    lines = check_chat_model(
        ScriptedModel(scripted_replies=["OK"]), "chat, decision tier", "gemini-3.5-flash-lite"
    )

    assert len(lines) == 1
    assert lines[0].startswith("chat, decision tier (gemini-3.5-flash-lite): answered 'OK' in ")


def test_a_used_up_daily_quota_is_named():
    lines = check_chat_model(
        ScriptedModel(scripted_replies=[gemini_per_day()]), "chat, writer tier", "m"
    )

    assert lines[0] == "chat, writer tier (m): refused"
    assert "  refused: HTTP 429" in lines
    assert f"  daily quota used up: {PER_DAY_QUOTA} (resets once a day)" in lines


def test_a_per_minute_refusal_shows_the_wait_the_vendor_asks_for():
    lines = describe_refusal(gemini_per_minute("39s"))

    assert "  the vendor asks to wait 39 s" in lines
    assert not any("daily quota" in line for line in lines)


def test_groqs_limit_headers_are_shown_with_its_refusal():
    refusal = groq_refusal(
        "requests per minute (RPM)",
        {"retry-after": "7", "x-ratelimit-limit-requests": "1000"},
    )

    lines = describe_refusal(refusal)

    assert "  the vendor asks to wait 7 s" in lines
    assert "  limit headers: [limits: limit-requests=1000]" in lines
    assert lines[-1].startswith("  vendor says: Error code: 429")


def test_the_configured_vendors_models_are_checked_through_the_gateways_builder(monkeypatch):
    built_models: list[str] = []

    def build_scripted_model(model_name: str) -> ScriptedModel:
        built_models.append(model_name)
        return ScriptedModel(scripted_replies=["OK"])

    monkeypatch.setattr(
        scripts.check_rate_limits, "build_configured_chat_model", build_scripted_model
    )
    monkeypatch.setattr(settings, "vre_chat_provider", "google_genai")
    monkeypatch.setattr(settings, "vre_chat_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "vre_writer_model", "gemini-3.1-flash-lite")

    lines = check_configured_vendor()

    assert built_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert lines[0] == "chat vendor: google_genai"
    assert lines[-1].startswith("Gemini sends no limit headers")
    assert "aistudio.google.com" in lines[-1]


class BlockAnsweringModel:
    """Answers as Gemini 3 does: content blocks, each with a thought signature."""

    def invoke(self, prompt: str) -> AIMessage:
        return AIMessage(
            content=[{"type": "text", "text": "OK", "extras": {"signature": "EpYBCpMB" * 8}}]
        )


def test_an_answer_in_content_blocks_is_shown_as_its_text():
    # Seen on the first real run: the whole block list, signature and all, was printed.
    lines = check_chat_model(BlockAnsweringModel(), "chat, decision tier", "gemini-3.5-flash-lite")

    assert lines[0].startswith("chat, decision tier (gemini-3.5-flash-lite): answered 'OK' in ")
    assert "signature" not in lines[0]


async def test_the_local_embedding_model_reports_its_vector_length(make_gateway):
    lines = await check_local_embeddings(make_gateway())

    assert len(lines) == 1
    expected_start = (
        f"embeddings ({settings.vre_embed_model}, local): "
        f"{SCRIPTED_VECTOR_DIMENSIONS} numbers a vector"
    )
    assert lines[0].startswith(expected_start)
    assert "no limits" in lines[0]


async def test_a_local_embedding_failure_is_reported_not_raised(make_gateway):
    broken_gateway = make_gateway(
        embedding_model=ScriptedEmbeddings(scripted_failures=[RuntimeError("model file missing")])
    )

    lines = await check_local_embeddings(broken_gateway)

    assert lines[0] == f"embeddings ({settings.vre_embed_model}, local): failed"
    assert "model file missing" in lines[1]
