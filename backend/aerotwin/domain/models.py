"""Core domain dataclasses (transport-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from aerotwin.domain.enums import (
    JobStatus,
    PDEType,
    SamplingStrategyType,
    SimulationMode,
    SolverBackend,
)


@dataclass(frozen=True)
class MeshBounds:
    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]


@dataclass
class ParsedMesh:
    """Normalized 3D turbine blade mesh representation."""

    vertices: np.ndarray  # shape (N, 3), float32, normalized to [-1, 1]^3
    faces: np.ndarray  # shape (M, 3), int32
    normals: np.ndarray  # shape (N, 3), float32
    bounds: MeshBounds
    source_format: str


@dataclass
class CollocationBatch:
    """Spatial-temporal collocation coordinates for PDE, BC, IC, and sensor data."""

    interior_xyzt: torch.Tensor  # (N_int, 4)
    boundary_xyzt: torch.Tensor  # (N_bc, 4)
    boundary_target_temp: torch.Tensor  # (N_bc, 1)
    initial_xyzt: torch.Tensor  # (N_ic, 4)
    initial_target_temp: torch.Tensor  # (N_ic, 1)
    sensor_xyzt: Optional[torch.Tensor] = None  # (N_s, 4)
    sensor_temp: Optional[torch.Tensor] = None  # (N_s, 1)


@dataclass(frozen=True)
class LossWeights:
    data: float = 1.0
    pde: float = 1.0
    bc: float = 1.0
    ic: float = 1.0


@dataclass(frozen=True)
class SamplingConfig:
    strategy: SamplingStrategyType = SamplingStrategyType.SOBOL
    interior_points: int = 8000
    boundary_points: int = 2000
    initial_points: int = 1500


@dataclass(frozen=True)
class PhysicsConfig:
    pde_type: PDEType = PDEType.HEAT_3D_TRANSIENT
    time_window_sec: float = 10.0
    initial_temp_k: float = 300.0
    boundary_temp_k: float = 1150.0
    thermal_diffusivity: float = 0.08
    true_conductivity_w_mk: float = 22.0
    sensor_dataset_id: Optional[str] = None
    discover_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingHyperparams:
    backend: SolverBackend = SolverBackend.PYTORCH_PINN
    epochs: int = 300
    batch_size: int = 4096
    learning_rate: float = 1e-3
    hidden_layers: int = 4
    hidden_width: int = 64
    use_fourier_features: bool = False
    loss_weights: LossWeights = field(default_factory=LossWeights)


@dataclass(frozen=True)
class TrainingEpochMetrics:
    epoch: int
    total_epochs: int
    loss_total: float
    loss_pde: float
    loss_bc: float
    loss_ic: float
    loss_data: float
    discovered_params: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditReport:
    simulation_id: str
    audit_passed: bool
    holdout_collocation_points: int
    mean_pde_residual: float
    max_pde_residual: float
    boundary_rmse_k: float
    energy_conservation_drift_pct: float
    discovered_parameters: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkComparison:
    simulation_id: str
    pinn_training_sec: float
    pinn_inference_ms: float
    cfd_reference_sec: float
    speedup_factor: float
    pinn_vs_cfd_l2_error_pct: float
    collocation_points: int
    device_used: str


@dataclass(frozen=True)
class TrainingResult:
    final_loss: float
    elapsed_sec: float
    history: list[TrainingEpochMetrics]
    discovered_parameters: dict[str, float]
    checkpoint_path: Optional[str] = None


@dataclass
class SimulationRecord:
    simulation_id: str
    name: str
    mesh_id: str
    mode: SimulationMode
    status: JobStatus
    pde_type: PDEType
    backend: SolverBackend
    config_json: dict[str, object]
    created_at: str
    updated_at: str
    discovered_params: dict[str, float] = field(default_factory=dict)
    checkpoint_key: Optional[str] = None
    frames_key: Optional[str] = None
    error_message: Optional[str] = None


@dataclass
class JobRecord:
    job_id: str
    simulation_id: str
    status: JobStatus
    current_epoch: int
    total_epochs: int
    latest_loss: Optional[float]
    created_at: str
    updated_at: str
    error_message: Optional[str] = None
