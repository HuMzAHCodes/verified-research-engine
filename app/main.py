"""FastAPI application factory, unified error handlers, and liveness check (D-118 to D-120).

CONCEPT: fastapi-basics. Exposes create_app() (and module-level app for
uvicorn) with OpenAPI metadata matching openapi.yaml, uniform ErrorResponse
exception handlers, and GET /health.
"""

import logging
from collections.abc import Sequence
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

API_TITLE = "Verified Research Engine API"
API_DESCRIPTION = "Research briefs with claim-level citation checks and a human approval gate."
API_VERSION = "0.1.0"


class ApiError(Exception):
    """Application error mapped directly to the API's ErrorResponse envelope."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class ErrorBody(BaseModel):
    """Uniform error detail payload matching openapi.yaml ErrorBody."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Top-level error wrapper matching openapi.yaml ErrorResponse."""

    detail: ErrorBody


class Health(BaseModel):
    """Liveness response matching openapi.yaml Health."""

    status: Literal["ok"] = "ok"
    version: str = API_VERSION


def error_json_response(status_code: int, code: str, message: str) -> JSONResponse:
    """Serialise an error into the single ErrorResponse JSON format."""
    body = ErrorResponse(detail=ErrorBody(code=code, message=message))
    return JSONResponse(status_code=status_code, content=body.model_dump())


def format_validation_message(errors: Sequence[Any]) -> str:
    """Summarise Pydantic/FastAPI validation errors into one readable string."""
    parts: list[str] = []
    for error in errors:
        location = [
            str(segment) for segment in error.get("loc", ()) if segment not in ("body", "query")
        ]
        field = ".".join(location) if location else "request"
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{field}: {message}")
    return "; ".join(parts) if parts else "Request validation failed."


def register_exception_handlers(app: FastAPI) -> None:
    """Install uniform ErrorResponse handlers across every error source (D-119)."""

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return error_json_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_json_response(422, "validation_error", format_validation_message(exc.errors()))

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        if isinstance(exc.detail, dict) and "code" in exc.detail and "message" in exc.detail:
            return error_json_response(
                exc.status_code, str(exc.detail["code"]), str(exc.detail["message"])
            )
        code = "not_found" if exc.status_code == 404 else f"http_{exc.status_code}"
        message = str(exc.detail) if exc.detail else "HTTP error."
        return error_json_response(exc.status_code, code, message)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return error_json_response(500, "internal_error", "An unexpected error occurred.")


def create_app() -> FastAPI:
    """Build and configure an isolated FastAPI application instance (D-118)."""
    application = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=API_VERSION,
        responses={422: {"model": ErrorResponse}},
    )
    register_exception_handlers(application)

    @application.get("/health", tags=["service"], summary="Liveness check", response_model=Health)
    async def health() -> Health:
        """Liveness probe returning service status and version without DB or MCP I/O (D-120)."""
        return Health(status="ok", version=API_VERSION)

    return application


app = create_app()
