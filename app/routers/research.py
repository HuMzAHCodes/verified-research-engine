"""Research endpoints: GET /research/{job_id} with UUID path check and status gate.

CONCEPT: get-and-path-params (D-121 to D-123). Validates job_id as a UUID
without changing OpenAPI's string type, resolves an injected JobReader, and
enforces draft vs final brief visibility (FR-JOB-02, FR-APR-04, FR-APR-07).
"""

from collections.abc import Mapping
from typing import Annotated, Any, Protocol
from uuid import UUID

from fastapi import APIRouter, Depends, Request

from app.errors import ApiError, ErrorResponse

router = APIRouter(prefix="/research", tags=["research"])


class JobReader(Protocol):
    """Read-only lookup interface implemented by Concept 6 (serving-the-graph)."""

    async def get_job(self, job_id: str) -> Mapping[str, Any] | None: ...


class NullJobReader:
    """Default reader used when no job store has been configured."""

    async def get_job(self, job_id: str) -> Mapping[str, Any] | None:
        return None


def parse_job_id(job_id: str) -> str:
    """Validate path job_id as a UUID while keeping OpenAPI type=string (D-122)."""
    try:
        return str(UUID(job_id))
    except (ValueError, AttributeError) as error:
        raise ApiError(422, "validation_error", "job_id must be a valid UUID.") from error


def get_job_reader(request: Request) -> JobReader:
    """Resolve the injected JobReader from app state (D-121)."""
    reader = getattr(request.app.state, "job_reader", None)
    return reader if reader is not None else NullJobReader()


def project_job_view(record: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce status-gated brief/error visibility (D-123, FR-APR-04, FR-APR-07)."""
    status = str(record["status"])
    raw_brief = record.get("brief")
    raw_error = record.get("error")

    brief: Any = None
    error: Any = None
    if status == "awaiting_approval":
        brief = {**raw_brief, "state": "draft"} if isinstance(raw_brief, Mapping) else raw_brief
    elif status == "completed":
        brief = {**raw_brief, "state": "final"} if isinstance(raw_brief, Mapping) else raw_brief
    elif status == "failed":
        error = raw_error

    return {
        "job_id": str(record["job_id"]),
        "topic": str(record["topic"]),
        "status": status,
        "document_ids": list(record.get("document_ids", ())),
        "created_at": str(record["created_at"]),
        "updated_at": str(record["updated_at"]),
        "error": error,
        "brief": brief,
    }


@router.get(
    "/{job_id}",
    summary="Job status, the draft while awaiting approval, the final brief once approved",
    responses={
        404: {"model": ErrorResponse, "description": "The job does not exist."},
        422: {"model": ErrorResponse, "description": "The request failed validation."},
    },
)
async def get_job(
    valid_job_id: Annotated[str, Depends(parse_job_id)],
    job_reader: Annotated[JobReader, Depends(get_job_reader)],
) -> dict[str, Any]:
    """Return job status and draft/final brief according to approval status."""
    record = await job_reader.get_job(valid_job_id)
    if record is None:
        raise ApiError(404, "job_not_found", f"No job with id {valid_job_id}.")
    return project_job_view(record)
