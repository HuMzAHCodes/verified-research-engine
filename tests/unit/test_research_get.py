"""Tests for GET /research/{job_id} path validation and status gating (D-121 to D-123).

CONCEPT: get-and-path-params.
"""

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


class InMemoryJobReader:
    """Test double storing job dicts by job_id."""

    def __init__(self, jobs: dict[str, dict[str, Any]] | None = None) -> None:
        self.jobs = jobs or {}

    async def get_job(self, job_id: str) -> Mapping[str, Any] | None:
        return self.jobs.get(job_id)


def job_record(status: str, **overrides: Any) -> dict[str, Any]:
    base = {
        "job_id": str(uuid4()),
        "topic": "Assess Symbotic",
        "status": status,
        "document_ids": ["doc-1"],
        "created_at": "2027-01-01T00:00:00Z",
        "updated_at": "2027-01-01T00:01:00Z",
        "error": None,
        "brief": None,
    }
    return {**base, **overrides}


def sample_brief(state: str = "draft") -> dict[str, Any]:
    return {
        "state": state,
        "text": "## Summary\n\nSymbotic automates warehouses. [Q1-F1]",
        "verification_summary": {"claims_checked": 1, "supported": 1, "unverified": 0},
        "source_mix": {"document_claims": 0, "web_claims": 1, "conflicts": 0},
        "claims": [],
        "conflicts": [],
        "sources": [],
    }


def test_openapi_keeps_job_id_as_string_path_parameter():
    schema = create_app().openapi()
    get_op = schema["paths"]["/research/{job_id}"]["get"]
    assert get_op["parameters"][0]["name"] == "job_id"
    assert get_op["parameters"][0]["schema"]["type"] == "string"


@pytest.mark.parametrize("status", ["queued", "running"])
def test_queued_and_running_jobs_omit_brief_and_error(status):
    # Even if storage holds stale fields, queued/running must return brief=None, error=None.
    record = job_record(
        status,
        brief=sample_brief("final"),
        error={"node": "planner", "message": "stale"},
    )
    client = TestClient(create_app(job_reader=InMemoryJobReader({record["job_id"]: record})))

    response = client.get(f"/research/{record['job_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == status
    assert body["brief"] is None
    assert body["error"] is None


def test_awaiting_approval_job_returns_draft_and_never_final_state():
    # FR-APR-04 / FR-APR-07 / TC-APR-02: awaiting approval must always carry state="draft".
    record = job_record("awaiting_approval", brief=sample_brief("final"))
    client = TestClient(create_app(job_reader=InMemoryJobReader({record["job_id"]: record})))

    response = client.get(f"/research/{record['job_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_approval"
    assert body["brief"]["state"] == "draft"
    assert body["error"] is None


def test_completed_job_returns_final_brief():
    # TC-JOB-02: completed job returns brief with state="final".
    record = job_record("completed", brief=sample_brief("draft"))
    client = TestClient(create_app(job_reader=InMemoryJobReader({record["job_id"]: record})))

    response = client.get(f"/research/{record['job_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["brief"]["state"] == "final"
    assert body["error"] is None


def test_failed_job_returns_error_and_hides_brief():
    record = job_record(
        "failed",
        brief=sample_brief("final"),
        error={"node": "web_researcher", "message": "search failed"},
    )
    client = TestClient(create_app(job_reader=InMemoryJobReader({record["job_id"]: record})))

    response = client.get(f"/research/{record['job_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["brief"] is None
    assert body["error"] == {"node": "web_researcher", "message": "search failed"}


def test_unknown_job_uuid_returns_404_job_not_found():
    missing_id = str(uuid4())
    client = TestClient(create_app())

    response = client.get(f"/research/{missing_id}")

    assert response.status_code == 404
    assert response.json() == {
        "detail": {"code": "job_not_found", "message": f"No job with id {missing_id}."}
    }


@pytest.mark.parametrize("bad_id", ["not-a-uuid", "1234", "bad-id-value"])
def test_malformed_job_id_returns_422_validation_error(bad_id):
    # TC-JOB-08: invalid UUID path parameter returns unified 422 ErrorResponse.
    client = TestClient(create_app())

    response = client.get(f"/research/{bad_id}")

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "validation_error"
