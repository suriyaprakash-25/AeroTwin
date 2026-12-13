"""Strict Pydantic v2 DTOs for /api/v1 request validation and response serialization."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from aerotwin.domain.enums import (
    JobStatus,
    PDEType,
    SamplingStrategyType,
    SimulationMode,
    SolverBackend,
)


class MeshSummaryResponse(BaseModel):
    mesh_id: str
    name: str
    source_format: str
    vertex_count: int
    face_count: int
    bounds: Dict[str, List[float]]
    created_at: str


class SensorPointsCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    points: List[List[float]] = Field(..., min_length=4)
    noise_std_k: float = Field(default=0.0, ge=0.0, le=100.0)
    true_conductivity_w_mk: Optional[float] = Field(default=None, gt=0.0, le=500.0)


class SyntheticSensorRequest(BaseModel):
    name: str = Field(default="Synthetic-Blade-Thermocouples", min_length=2, max_length=120)
    mesh_id: str
    sample_count: int = Field(default=120, ge=8, le=5000)
    time_window_sec: float = Field(default=10.0, gt=0.1, le=60.0)
    initial_temp_k: float = Field(default=300.0, ge=50.0, le=2000.0)
    boundary_temp_k: float = Field(default=1150.0, ge=100.0, le=3500.0)
    true_conductivity_w_mk: float = Field(default=22.0, gt=0.1, le=500.0)
    noise_std_k: float = Field(default=1.5, ge=0.0, le=50.0)


class SensorDatasetResponse(BaseModel):
    dataset_id: str
    name: str
    sample_count: int
    noise_std_k: float
    true_conductivity_w_mk: Optional[float]
    created_at: str


class SamplingRequest(BaseModel):
    strategy: SamplingStrategyType = SamplingStrategyType.SOBOL
    interior_points: int = Field(default=4096, ge=64, le=10_000_000)
    boundary_points: int = Field(default=1024, ge=32, le=1_000_000)
    initial_points: int = Field(default=1024, ge=32, le=1_000_000)


class PhysicsRequest(BaseModel):
    time_window_sec: float = Field(default=10.0, gt=0.1, le=60.0)
    initial_temp_k: float = Field(default=300.0, ge=50.0, le=2000.0)
    boundary_temp_k: float = Field(default=1150.0, ge=100.0, le=3500.0)
    thermal_diffusivity: float = Field(default=0.08, gt=0.0001, le=10.0)
    true_conductivity_w_mk: float = Field(default=22.0, gt=0.1, le=500.0)
    sensor_dataset_id: Optional[str] = None
    discover_parameters: List[str] = Field(default_factory=list)


class LossWeightsRequest(BaseModel):
    data: float = Field(default=1.0, ge=0.0, le=1000.0)
    pde: float = Field(default=1.0, ge=0.0, le=1000.0)
    bc: float = Field(default=1.0, ge=0.0, le=1000.0)
    ic: float = Field(default=1.0, ge=0.0, le=1000.0)


class TrainingRequest(BaseModel):
    backend: SolverBackend = SolverBackend.PYTORCH_PINN
    epochs: int = Field(default=200, ge=5, le=100_000)
    batch_size: int = Field(default=4096, ge=64, le=262_144)
    learning_rate: float = Field(default=1e-3, gt=1e-6, le=1.0)
    hidden_layers: int = Field(default=4, ge=1, le=16)
    hidden_width: int = Field(default=64, ge=8, le=512)
    use_fourier_features: bool = False
    loss_weights: LossWeightsRequest = Field(default_factory=LossWeightsRequest)


class CreateSimulationRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    mesh_id: str
    mode: SimulationMode = SimulationMode.FORWARD
    pde_type: PDEType = PDEType.HEAT_3D_TRANSIENT
    sampling: SamplingRequest = Field(default_factory=SamplingRequest)
    physics: PhysicsRequest = Field(default_factory=PhysicsRequest)
    training: TrainingRequest = Field(default_factory=TrainingRequest)


class SimulationAcceptedResponse(BaseModel):
    simulation_id: str
    job_id: str
    status: JobStatus
    links: Dict[str, str]


class SimulationResponse(BaseModel):
    simulation_id: str
    name: str
    mesh_id: str
    mode: SimulationMode
    status: JobStatus
    pde_type: PDEType
    backend: SolverBackend
    discovered_params: Dict[str, float]
    error_message: Optional[str]
    created_at: str
    updated_at: str


class JobResponse(BaseModel):
    job_id: str
    simulation_id: str
    status: JobStatus
    current_epoch: int
    total_epochs: int
    latest_loss: Optional[float]
    error_message: Optional[str]
    created_at: str
    updated_at: str


class InferPointsRequest(BaseModel):
    coords_xyzt: List[List[float]] = Field(..., min_length=1, max_length=50000)


class InferPointsResponse(BaseModel):
    simulation_id: str
    count: int
    temperatures_k: List[float]


class PhysicsAuditResponse(BaseModel):
    simulation_id: str
    audit_passed: bool
    holdout_collocation_points: int
    mean_pde_residual: float
    max_pde_residual: float
    boundary_rmse_k: float
    energy_conservation_drift_pct: float
    discovered_parameters: Dict[str, Dict[str, float]]


class BenchmarkResponse(BaseModel):
    simulation_id: str
    pinn_training_sec: float
    pinn_inference_ms: float
    cfd_reference_sec: float
    speedup_factor: float
    pinn_vs_cfd_l2_error_pct: float
    collocation_points: int
    device_used: str
