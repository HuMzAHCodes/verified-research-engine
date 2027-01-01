"""Tests for FastAPI app factory, health check, and error handlers (D-118 to D-120).

CONCEPT: fastapi-basics.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.main import API_DESCRIPTION, API_TITLE, API_VERSION, ApiError, create_app


class EchoPayload(BaseModel):
    topic: str


def test_create_app_returns_isolated_instances_with_openapi_metadata():
    first_app = create_app()
    second_app = create_app()

    assert isinstance(first_app, FastAPI)
    assert first_app is not second_app
    schema = first_app.openapi()
    assert schema["info"]["title"] == API_TITLE
    assert schema["info"]["version"] == API_VERSION
    assert schema["info"]["description"] == API_DESCRIPTION
    assert "/health" in schema["paths"]


def test_health_endpoint_returns_ok_and_version():
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": API_VERSION}


def test_request_validation_error_uses_unified_error_response_shape():
    test_app = create_app()

    @test_app.post("/echo")
    async def echo(payload: EchoPayload) -> dict[str, str]:
        return {"topic": payload.topic}

    client = TestClient(test_app)
    response = client.post("/echo", json={})

    assert response.status_code == 422
    body = response.json()
    assert body["detail"]["code"] == "validation_error"
    assert "topic" in body["detail"]["message"]


def test_api_error_handler_preserves_status_code_and_message():
    test_app = create_app()

    @test_app.get("/missing-job")
    async def missing_job() -> None:
        raise ApiError(404, "job_not_found", "No job with id abc.")

    client = TestClient(test_app)
    response = client.get("/missing-job")

    assert response.status_code == 404
    assert response.json() == {
        "detail": {"code": "job_not_found", "message": "No job with id abc."}
    }


def test_unknown_route_uses_unified_error_response_shape():
    client = TestClient(create_app())

    response = client.get("/no-such-endpoint")

    assert response.status_code == 404
    body = response.json()
    assert body["detail"]["code"] == "not_found"
    assert isinstance(body["detail"]["message"], str) and body["detail"]["message"]


def test_unhandled_exception_returns_generic_internal_error_without_leaking_details():
    test_app = create_app()

    @test_app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("secret database detail should not leak")

    client = TestClient(test_app, raise_server_exceptions=False)
    response = client.get("/boom")

    assert response.status_code == 500
    assert response.json() == {
        "detail": {"code": "internal_error", "message": "An unexpected error occurred."}
    }
    assert "secret database detail" not in response.text
