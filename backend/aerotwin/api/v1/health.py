"""Health and readiness endpoint (/api/v1/health)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from aerotwin import __version__
from aerotwin.api.dependencies import AppContainer, get_container
from aerotwin.core.device import ComputeDeviceRegistry

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    """Return service health, compute hardware acceleration info, and DLQ status."""
    return {
        "status": "healthy",
        "version": __version__,
        "api_version": "v1",
        "environment": container.config_mgr.settings.env,
        "compute": ComputeDeviceRegistry.get_instance().device_summary(),
        "dead_letter_count": len(container.task_queue.dead_letters()),
    }
