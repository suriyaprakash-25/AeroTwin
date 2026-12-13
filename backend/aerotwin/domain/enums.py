"""Domain enums for AeroTwin simulation, meshing, security, and job orchestration."""

from __future__ import annotations

from enum import Enum


class UserRole(str, Enum):
    ENGINEER = "ENGINEER"
    RESEARCHER = "RESEARCHER"
    ADMIN = "ADMIN"


class SimulationMode(str, Enum):
    FORWARD = "FORWARD"
    INVERSE = "INVERSE"


class PDEType(str, Enum):
    HEAT_2D_TRANSIENT = "HEAT_2D_TRANSIENT"
    HEAT_3D_TRANSIENT = "HEAT_3D_TRANSIENT"
    CONJUGATE_NAVIER_STOKES_HEAT = "CONJUGATE_NAVIER_STOKES_HEAT"


class SamplingStrategyType(str, Enum):
    UNIFORM = "UNIFORM"
    LHS = "LHS"
    SOBOL = "SOBOL"
    RAR = "RAR"


class SolverBackend(str, Enum):
    PYTORCH_PINN = "PYTORCH_PINN"
    DEEPXDE_PYTORCH = "DEEPXDE_PYTORCH"


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    FAILED_DIVERGED = "FAILED_DIVERGED"
    CANCELLED = "CANCELLED"
