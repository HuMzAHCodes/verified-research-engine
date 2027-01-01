"""Shared HTTP error types and ErrorResponse envelope for FastAPI routers (D-119)."""

from pydantic import BaseModel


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
