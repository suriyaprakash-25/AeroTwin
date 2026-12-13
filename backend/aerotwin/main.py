"""FastAPI application composition root for AeroTwin."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from aerotwin import __version__
from aerotwin.api.dependencies import AppContainer
from aerotwin.api.v1.router import v1_router
from aerotwin.core.config import ConfigManager
from aerotwin.core.exceptions import AeroTwinError, ProblemDetail


import utils.transport
import utils.session
def create_app(config_mgr: Optional[ConfigManager] = None) -> FastAPI:
    """Create and wire the FastAPI AeroTwin application."""
    cfg = config_mgr or ConfigManager.get_instance()
    settings = cfg.settings

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        container: AppContainer = application.state.container
        container.mesh_service.ensure_default_turbine_blade()
        try:
            yield
        finally:
            container.task_queue.shutdown(wait=False)

    app = FastAPI(
        title="AeroTwin — Physics-Informed Neural Network Digital Twin API",
        version=__version__,
        description="Industrial Digital Twin & SciML platform for 3D turbine blade thermal prediction and inverse parameter discovery.",
        lifespan=lifespan,
    )
    app.state.container = AppContainer(cfg)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.security.allowed_cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Frame-Count", "X-Vertex-Count", "X-Min-Temp-K", "X-Max-Temp-K", "X-Times-Json"],
    )

    @app.exception_handler(AeroTwinError)
    async def handle_aerotwin_error(request: Request, exc: AeroTwinError) -> JSONResponse:
        problem = ProblemDetail(
            type=exc.error_type,
            title=exc.title,
            status=exc.status_code,
            detail=exc.detail,
            instance=str(request.url.path),
            trace_id=f"req_{uuid.uuid4().hex[:8]}",
        )
        return JSONResponse(status_code=exc.status_code, content=problem.to_dict())

    app.include_router(v1_router, prefix=settings.api_prefix)

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    if frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
