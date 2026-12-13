"""Sensor telemetry endpoints (/api/v1/sensor-datasets) for Inverse Discovery."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, File, Form, UploadFile

from aerotwin.api.dependencies import AppContainer, get_container, get_current_principal, rate_limit_guard
from aerotwin.api.schemas import (
    SensorDatasetResponse,
    SensorPointsCreateRequest,
    SyntheticSensorRequest,
)
from aerotwin.core.security import AuthPrincipal, require_roles
from aerotwin.domain.enums import UserRole

router = APIRouter(prefix="/sensor-datasets", tags=["Sensors"])


@router.post("", response_model=SensorDatasetResponse, status_code=201)
def create_sensor_dataset(
    body: SensorPointsCreateRequest,
    principal: AuthPrincipal = Depends(get_current_principal),
    _: None = Depends(rate_limit_guard),
    container: AppContainer = Depends(get_container),
) -> SensorDatasetResponse:
    require_roles(principal, {UserRole.ENGINEER, UserRole.RESEARCHER, UserRole.ADMIN})
    meta = container.sensor_service.ingest_points(
        name=body.name,
        points=body.points,
        noise_std_k=body.noise_std_k,
        true_conductivity_w_mk=body.true_conductivity_w_mk,
    )
    return SensorDatasetResponse(**asdict(meta))


@router.post("/upload-csv", response_model=SensorDatasetResponse, status_code=201)
async def upload_sensor_csv(
    name: str = Form(...),
    noise_std_k: float = Form(default=0.0),
    file: UploadFile = File(...),
    principal: AuthPrincipal = Depends(get_current_principal),
    _: None = Depends(rate_limit_guard),
    container: AppContainer = Depends(get_container),
) -> SensorDatasetResponse:
    require_roles(principal, {UserRole.ENGINEER, UserRole.RESEARCHER, UserRole.ADMIN})
    raw = await file.read()
    meta = container.sensor_service.ingest_csv(name=name, csv_bytes=raw, noise_std_k=noise_std_k)
    return SensorDatasetResponse(**asdict(meta))


@router.post("/synthetic", response_model=SensorDatasetResponse, status_code=201)
def create_synthetic_sensor_dataset(
    body: SyntheticSensorRequest,
    principal: AuthPrincipal = Depends(get_current_principal),
    _: None = Depends(rate_limit_guard),
    container: AppContainer = Depends(get_container),
) -> SensorDatasetResponse:
    require_roles(principal, {UserRole.ENGINEER, UserRole.RESEARCHER, UserRole.ADMIN})
    meta = container.sensor_service.generate_synthetic_blade_sensors(
        name=body.name,
        mesh_id=body.mesh_id,
        sample_count=body.sample_count,
        time_window_sec=body.time_window_sec,
        initial_temp_k=body.initial_temp_k,
        boundary_temp_k=body.boundary_temp_k,
        true_conductivity_w_mk=body.true_conductivity_w_mk,
        noise_std_k=body.noise_std_k,
    )
    return SensorDatasetResponse(**asdict(meta))
