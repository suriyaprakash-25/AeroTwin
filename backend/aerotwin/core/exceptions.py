"""Domain exceptions and RFC 7807 Problem Details helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ProblemDetail:
    """RFC 7807 error payload."""

    type: str
    title: str
    status: int
    detail: str
    instance: str
    trace_id: Optional[str] = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "type": self.type,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "instance": self.instance,
        }
        if self.trace_id:
            payload["trace_id"] = self.trace_id
        return payload


class AeroTwinError(Exception):
    """Base application error carrying HTTP status and RFC 7807 metadata."""

    status_code: int = 500
    error_type: str = "https://aerotwin.infotact.internal/errors/internal-error"
    title: str = "Internal Server Error"

    def __init__(self, detail: str, status_code: Optional[int] = None, title: Optional[str] = None) -> None:
        super().__init__(detail)
        self.detail = detail
        if status_code is not None:
            self.status_code = status_code
        if title is not None:
            self.title = title


class ValidationError(AeroTwinError):
    status_code = 422
    error_type = "https://aerotwin.infotact.internal/errors/validation-error"
    title = "Validation Error"


class ResourceNotFoundError(AeroTwinError):
    status_code = 404
    error_type = "https://aerotwin.infotact.internal/errors/not-found"
    title = "Resource Not Found"


class AuthenticationError(AeroTwinError):
    status_code = 401
    error_type = "https://aerotwin.infotact.internal/errors/unauthorized"
    title = "Unauthorized"


class AuthorizationError(AeroTwinError):
    status_code = 403
    error_type = "https://aerotwin.infotact.internal/errors/forbidden"
    title = "Forbidden"


class RateLimitExceededError(AeroTwinError):
    status_code = 429
    error_type = "https://aerotwin.infotact.internal/errors/rate-limited"
    title = "Rate Limit Exceeded"


class PhysicsDivergenceError(AeroTwinError):
    status_code = 422
    error_type = "https://aerotwin.infotact.internal/errors/physics-divergence"
    title = "Physics Optimization Diverged"
