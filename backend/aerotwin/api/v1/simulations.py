"""Simulation lifecycle, 10s Digital Twin frames, inference, Physics Audit, and CFD benchmarks (/api/v1/simulations)."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import List, Optional

from fastapi import APIRouter, Depends, Header, Query, Response

from aerotwin.api.dependencies import AppContainer, get_container, get_current_principal, rate_limit_guard
from aerotwin.api.schemas import (
    BenchmarkResponse,
    CreateSimulationRequest,
    InferPointsRequest,
    InferPointsResponse,
    PhysicsAuditResponse,
    SimulationAcceptedResponse,
    SimulationResponse,
)
from aerotwin.core.security import AuthPrincipal, require_roles
from aerotwin.domain.enums import SimulationMode, UserRole
from aerotwin.domain.models import LossWeights, PhysicsConfig, SamplingConfig, TrainingHyperparams

router = APIRouter(prefix="/simulations", tags=["Simulations"])


@router.post("", response_model=SimulationAcceptedResponse, status_code=202)
def create_simulation(
    body: CreateSimulationRequest,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    principal: AuthPrincipal = Depends(get_current_principal),
    _: None = Depends(rate_limit_guard),
    container: AppContainer = Depends(get_container),
) -> SimulationAcceptedResponse:
    require_roles(principal, {UserRole.ENGINEER, UserRole.RESEARCHER, UserRole.ADMIN})

    sampling_cfg = SamplingConfig(
        strategy=body.sampling.strategy,
        interior_points=body.sampling.interior_points,
        boundary_points=body.sampling.boundary_points,
        initial_points=body.sampling.initial_points,
    )
    physics_cfg = PhysicsConfig(
        pde_type=body.pde_type,
        time_window_sec=body.physics.time_window_sec,
        initial_temp_k=body.physics.initial_temp_k,
        boundary_temp_k=body.physics.boundary_temp_k,
        thermal_diffusivity=body.physics.thermal_diffusivity,
        true_conductivity_w_mk=body.physics.true_conductivity_w_mk,
        sensor_dataset_id=body.physics.sensor_dataset_id,
        discover_parameters=tuple(body.physics.discover_parameters),
    )
    hyperparams = TrainingHyperparams(
        backend=body.training.backend,
        epochs=body.training.epochs,
        batch_size=body.training.batch_size,
        learning_rate=body.training.learning_rate,
        hidden_layers=body.training.hidden_layers,
        hidden_width=body.training.hidden_width,
        use_fourier_features=body.training.use_fourier_features,
        loss_weights=LossWeights(
            data=body.training.loss_weights.data,
            pde=body.training.loss_weights.pde,
            bc=body.training.loss_weights.bc,
            ic=body.training.loss_weights.ic,
        ),
    )

    sim_rec, job_rec = container.simulation_service.launch_simulation(
        name=body.name,
        mesh_id=body.mesh_id,
        mode=body.mode,
        sampling_cfg=sampling_cfg,
        physics_cfg=physics_cfg,
        hyperparams=hyperparams,
        idempotency_key=idempotency_key,
    )
    prefix = container.config_mgr.settings.api_prefix
    return SimulationAcceptedResponse(
        simulation_id=sim_rec.simulation_id,
        job_id=job_rec.job_id,
        status=sim_rec.status,
        links={
            "self": f"{prefix}/simulations/{sim_rec.simulation_id}",
            "job": f"{prefix}/jobs/{job_rec.job_id}",
            "ws_stream": f"{prefix}/ws/jobs/{job_rec.job_id}",
        },
    )


@router.get("", response_model=List[SimulationResponse])
def list_simulations(
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    mode: Optional[SimulationMode] = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> List[SimulationResponse]:
    items = container.simulation_service.list_simulations(limit=limit, offset=offset, mode=mode)
    return [
        SimulationResponse(
            simulation_id=s.simulation_id,
            name=s.name,
            mesh_id=s.mesh_id,
            mode=s.mode,
            status=s.status,
            pde_type=s.pde_type,
            backend=s.backend,
            discovered_params=s.discovered_params,
            error_message=s.error_message,
            created_at=s.created_at,
            updated_at=s.updated_at,
        )
        for s in items
    ]


@router.get("/{simulation_id}", response_model=SimulationResponse)
def get_simulation(simulation_id: str, container: AppContainer = Depends(get_container)) -> SimulationResponse:
    s = container.simulation_service.get_simulation(simulation_id)
    return SimulationResponse(
        simulation_id=s.simulation_id,
        name=s.name,
        mesh_id=s.mesh_id,
        mode=s.mode,
        status=s.status,
        pde_type=s.pde_type,
        backend=s.backend,
        discovered_params=s.discovered_params,
        error_message=s.error_message,
        created_at=s.created_at,
        updated_at=s.updated_at,
    )


@router.delete("/{simulation_id}", status_code=204)
def delete_simulation(
    simulation_id: str,
    principal: AuthPrincipal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
) -> Response:
    require_roles(principal, {UserRole.ENGINEER, UserRole.RESEARCHER, UserRole.ADMIN})
    container.simulation_service.delete_simulation(simulation_id)
    return Response(status_code=204)


@router.get("/{simulation_id}/history")
def get_simulation_history(
    simulation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    history = container.simulation_service.get_simulation_history(simulation_id)
    return {"simulation_id": simulation_id, "history": history}


@router.get("/{simulation_id}/frames")
def get_playback_frames(
    simulation_id: str,
    t_start: float = Query(default=0.0, ge=0.0),
    t_end: float = Query(default=10.0, gt=0.0),
    format: str = Query(default="float32", pattern="^(float32|json)$"),
    container: AppContainer = Depends(get_container),
) -> Response:
    times, frames = container.simulation_service.get_playback_frames(
        simulation_id=simulation_id,
        t_start=t_start,
        t_end=t_end,
    )
    if format == "json":
        payload = {
            "simulation_id": simulation_id,
            "frame_count": int(frames.shape[0]),
            "vertex_count": int(frames.shape[1]),
            "times": [round(float(t), 4) for t in times],
            "min_temp_k": float(frames.min()),
            "max_temp_k": float(frames.max()),
            "frames": frames.tolist(),
        }
        return Response(content=json.dumps(payload), media_type="application/json")

    headers = {
        "X-Frame-Count": str(frames.shape[0]),
        "X-Vertex-Count": str(frames.shape[1]),
        "X-Min-Temp-K": f"{float(frames.min()):.4f}",
        "X-Max-Temp-K": f"{float(frames.max()):.4f}",
        "X-Times-Json": json.dumps([round(float(t), 4) for t in times]),
    }
    return Response(content=frames.tobytes(), media_type="application/octet-stream", headers=headers)


@router.post("/{simulation_id}/infer", response_model=InferPointsResponse)
def infer_points(
    simulation_id: str,
    body: InferPointsRequest,
    container: AppContainer = Depends(get_container),
) -> InferPointsResponse:
    temps = container.simulation_service.infer_points(simulation_id, body.coords_xyzt)
    return InferPointsResponse(simulation_id=simulation_id, count=len(temps), temperatures_k=temps)


@router.get("/{simulation_id}/physics-audit", response_model=PhysicsAuditResponse)
def get_physics_audit(simulation_id: str, container: AppContainer = Depends(get_container)) -> PhysicsAuditResponse:
    report = container.simulation_service.get_physics_audit(simulation_id)
    return PhysicsAuditResponse(**asdict(report))


@router.get("/{simulation_id}/benchmarks", response_model=BenchmarkResponse)
def get_benchmarks(simulation_id: str, container: AppContainer = Depends(get_container)) -> BenchmarkResponse:
    bench = container.simulation_service.get_benchmarks(simulation_id)
    return BenchmarkResponse(**asdict(bench))
