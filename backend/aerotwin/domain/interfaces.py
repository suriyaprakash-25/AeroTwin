"""Segregated domain interfaces (Interface Segregation & Dependency Inversion Principles)."""

from __future__ import annotations

from typing import Optional, Protocol

import numpy as np
import torch

from aerotwin.domain.models import (
    AuditReport,
    CollocationBatch,
    ParsedMesh,
    PhysicsConfig,
    SamplingConfig,
    TrainingEpochMetrics,
    TrainingResult,
)


class MeshParser(Protocol):
    """Strategy protocol for parsing a specific 3D CAD/mesh format."""

    def parse(self, raw_bytes: bytes) -> ParsedMesh:
        ...


class CollocationSampler(Protocol):
    """Strategy protocol for sampling spatial-temporal collocation points."""

    def sample(
        self,
        mesh: ParsedMesh,
        sampling_cfg: SamplingConfig,
        physics_cfg: PhysicsConfig,
        sensor_xyzt: Optional[torch.Tensor] = None,
        sensor_temp: Optional[torch.Tensor] = None,
    ) -> CollocationBatch:
        ...


class PhysicsLossStrategy(Protocol):
    """Strategy protocol for computing governing PDE and boundary/initial residuals."""

    def compute_pde_residual(
        self,
        model: torch.nn.Module,
        coords_xyzt: torch.Tensor,
        physical_params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        ...

    def compute_boundary_loss(
        self,
        model: torch.nn.Module,
        bc_xyzt: torch.Tensor,
        target_temp: torch.Tensor,
    ) -> torch.Tensor:
        ...

    def compute_initial_loss(
        self,
        model: torch.nn.Module,
        ic_xyzt: torch.Tensor,
        target_temp: torch.Tensor,
    ) -> torch.Tensor:
        ...


class TrainingObserver(Protocol):
    """Observer protocol reacting to PINN training lifecycle events."""

    def on_epoch_end(self, metrics: TrainingEpochMetrics, model: torch.nn.Module, params: dict[str, torch.Tensor]) -> None:
        ...

    def on_run_complete(self, result: TrainingResult) -> None:
        ...


class TrainableSolver(Protocol):
    """Segregated training capability for PINN solvers."""

    def train(
        self,
        collocation: CollocationBatch,
        observers: list[TrainingObserver],
    ) -> TrainingResult:
        ...


class PredictableField(Protocol):
    """Segregated inference capability for PINN field prediction."""

    def predict(self, coords_xyzt: torch.Tensor) -> torch.Tensor:
        ...


class InverseDiscoverable(Protocol):
    """Segregated capability for solvers estimating physical parameters from data."""

    def get_discovered_parameters(self) -> dict[str, float]:
        ...


class PhysicsAuditable(Protocol):
    """Segregated capability for verifying PDE compliance on holdout collocation grids."""

    def audit(self, simulation_id: str, holdout_points: int) -> AuditReport:
        ...


class ArtifactStorePort(Protocol):
    """Repository port for binary mesh, checkpoint, and Float32 playback frame storage."""

    def put_bytes(self, key: str, data: bytes) -> str:
        ...

    def get_bytes(self, key: str) -> bytes:
        ...

    def delete(self, key: str) -> None:
        ...

    def exists(self, key: str) -> bool:
        ...


class MeshConverter(Protocol):
    """Helper protocol for converting numpy mesh vertices into query tensors."""

    def build_frame_coords(self, vertices: np.ndarray, time_sec: float) -> torch.Tensor:
        ...
