"""Security utilities: JWT/RBAC verification, CAD upload sanitization, and rate limiting."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Deque, Iterable

from aerotwin.core.config import ConfigManager
from aerotwin.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    RateLimitExceededError,
    ValidationError,
)
from aerotwin.domain.enums import UserRole


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated user identity and role."""

    subject: str
    role: UserRole


class JWTManager:
    """Stateless HS256 JWT issuer and verifier without external crypto fragility."""

    def __init__(self, secret: str, ttl_seconds: int = 3600) -> None:
        self._secret = secret.encode("utf-8")
        self._ttl_seconds = ttl_seconds

    def issue_token(self, subject: str, role: UserRole) -> str:
        now = int(time.time())
        header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
        payload = _b64url_encode(
            json.dumps(
                {"sub": subject, "role": role.value, "iat": now, "exp": now + self._ttl_seconds},
                separators=(",", ":"),
            ).encode("utf-8")
        )
        signing_input = f"{header}.{payload}".encode("ascii")
        signature = _b64url_encode(hmac.new(self._secret, signing_input, hashlib.sha256).digest())
        return f"{header}.{payload}.{signature}"

    def verify_token(self, token: str) -> AuthPrincipal:
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthenticationError("Malformed bearer token.")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(self._secret, signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b64, expected_sig):
            raise AuthenticationError("Invalid token signature.")
        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise AuthenticationError("Invalid token payload.") from exc

        exp = int(payload.get("exp", 0))
        if exp < int(time.time()):
            raise AuthenticationError("Token has expired.")
        try:
            role = UserRole(str(payload["role"]))
            subject = str(payload["sub"])
        except (KeyError, ValueError) as exc:
            raise AuthenticationError("Token missing required claims.") from exc
        return AuthPrincipal(subject=subject, role=role)


def require_roles(principal: AuthPrincipal, allowed: Iterable[UserRole]) -> None:
    """Enforce Role-Based Access Control (RBAC)."""
    if principal.role not in set(allowed):
        raise AuthorizationError(f"Role '{principal.role.value}' is not permitted for this operation.")


def validate_mesh_upload(filename: str, payload: bytes) -> str:
    """Validate uploaded CAD mesh extension, non-empty content, and size cap; return safe extension."""
    settings = ConfigManager.get_instance().settings.security
    if not filename:
        raise ValidationError("Uploaded file must have a valid filename.")
    ext = Path(Path(filename).name).suffix.lower()
    if ext not in settings.allowed_mesh_extensions:
        allowed = ", ".join(settings.allowed_mesh_extensions)
        raise ValidationError(f"Unsupported mesh extension '{ext}'. Allowed: {allowed}.")
    if len(payload) == 0:
        raise ValidationError("Uploaded mesh file is empty.")
    if len(payload) > settings.max_upload_bytes:
        raise ValidationError(f"Uploaded mesh exceeds max size of {settings.max_upload_bytes} bytes.")
    return ext


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._events: dict[str, Deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                raise RateLimitExceededError("Too many requests; please retry shortly.")
            bucket.append(now)
