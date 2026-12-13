"""Aggregated /api/v1 FastAPI router."""

from __future__ import annotations

from fastapi import APIRouter

from aerotwin.api.v1 import health, heat_pinn, jobs, meshes, sensors, simulations

v1_router = APIRouter()
v1_router.include_router(health.router)
v1_router.include_router(heat_pinn.router)
v1_router.include_router(meshes.router)
v1_router.include_router(sensors.router)
v1_router.include_router(simulations.router)
v1_router.include_router(jobs.router)
