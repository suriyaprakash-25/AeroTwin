"""Composition container and FastAPI dependency injection providers."""

from __future__ import annotations

from typing import Optional

from fastapi import Depends, Header, Request

from aerotwin.core.cache import InMemoryTTLCache
from aerotwin.core.config import ConfigManager
from aerotwin.core.exceptions import AuthenticationError
from aerotwin.core.messaging import InProcessPubSub, ThreadPoolTaskQueue
from aerotwin.core.security import AuthPrincipal, JWTManager, SlidingWindowRateLimiter
from aerotwin.domain.enums import UserRole
from aerotwin.repositories.artifact_repository import LocalArtifactStore
from aerotwin.repositories.database import DatabaseManager
from aerotwin.repositories.mesh_repository import MeshRepository, SensorDatasetRepository
from aerotwin.repositories.simulation_repository import (
    AuditRepository,
    BenchmarkRepository,
    JobRepository,
    SimulationRepository,
)
from aerotwin.services.mesh_service import MeshService
from aerotwin.services.sensor_service import SensorService
from aerotwin.services.simulation_service import SimulationService


class AppContainer:
    """Wires layered repositories, caches, messaging, and services (DIP)."""

    def __init__(self, config_mgr: Optional[ConfigManager] = None) -> None:
        self.config_mgr = config_mgr or ConfigManager.get_instance()
        settings = self.config_mgr.settings

        self.db = DatabaseManager(settings.database_url)
        self.artifact_store = LocalArtifactStore(settings.artifact_dir)
        self.cache = InMemoryTTLCache(max_entries=256)
        self.pubsub = InProcessPubSub()
        self.task_queue = ThreadPoolTaskQueue(max_workers=2)
        self.jwt_manager = JWTManager(
            secret=settings.security.jwt_secret,
            ttl_seconds=settings.security.token_ttl_seconds,
        )
        self.rate_limiter = SlidingWindowRateLimiter(max_requests=settings.security.rate_limit_per_minute)

        self.mesh_repo = MeshRepository(self.db)
        self.sensor_repo = SensorDatasetRepository(self.db)
        self.sim_repo = SimulationRepository(self.db)
        self.job_repo = JobRepository(self.db)
        self.audit_repo = AuditRepository(self.db)
        self.benchmark_repo = BenchmarkRepository(self.db)

        self.mesh_service = MeshService(self.mesh_repo, self.artifact_store, self.cache)
        self.sensor_service = SensorService(self.sensor_repo, self.artifact_store, self.mesh_service)
        self.simulation_service = SimulationService(
            sim_repo=self.sim_repo,
            job_repo=self.job_repo,
            audit_repo=self.audit_repo,
            benchmark_repo=self.benchmark_repo,
            mesh_service=self.mesh_service,
            sensor_service=self.sensor_service,
            artifact_store=self.artifact_store,
            cache=self.cache,
            task_queue=self.task_queue,
            pubsub=self.pubsub,
        )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_current_principal(
    authorization: Optional[str] = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> AuthPrincipal:
    """Verify Bearer JWT if provided; allow local ENGINEER session in development mode."""
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise AuthenticationError("Authorization header must use Bearer <token> format.")
        return container.jwt_manager.verify_token(token)

    if container.config_mgr.settings.env == "development":
        return AuthPrincipal(subject="local-dev-engineer", role=UserRole.ENGINEER)
    raise AuthenticationError("Missing Bearer token.")


def rate_limit_guard(
    request: Request,
    container: AppContainer = Depends(get_container),
) -> None:
    client_host = request.client.host if request.client else "unknown"
    container.rate_limiter.check(client_host)
