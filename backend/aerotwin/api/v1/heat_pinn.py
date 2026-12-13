"""Week 1 Heat-PINN endpoint for predicting T(x, y, z, t) and evaluating 2D/3D PDE residuals."""

from __future__ import annotations

from typing import List

import torch
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from aerotwin.api.dependencies import AppContainer, get_container
from aerotwin.core.config import ConfigManager
from aerotwin.core.device import ComputeDeviceRegistry
from aerotwin.core.exceptions import ValidationError
from aerotwin.domain.enums import PDEType
from aerotwin.physics.losses import PhysicsLossFactory
from aerotwin.sciml.networks import ThermalPINNNet

router = APIRouter(prefix="/models/heat-pinn", tags=["Week 1 Heat-PINN"])


class HeatPINNPredictRequest(BaseModel):
    pde_type: PDEType = PDEType.HEAT_3D_TRANSIENT
    coords_xyzt: List[List[float]] = Field(..., min_length=1, max_length=1000)
    thermal_diffusivity: float = Field(default=0.08, gt=0.0001, le=10.0)
    initial_temp_k: float = Field(default=300.0, ge=50.0, le=2000.0)
    boundary_temp_k: float = Field(default=1150.0, ge=100.0, le=3500.0)


class HeatPINNPredictResponse(BaseModel):
    pde_type: PDEType
    device: str
    architecture: str
    count: int
    predictions_k: List[float]
    pde_residuals: List[float]
    mean_abs_residual: float


@router.post("/predict", response_model=HeatPINNPredictResponse)
def predict_temperature_week1(
    body: HeatPINNPredictRequest,
    container: AppContainer = Depends(get_container),
) -> HeatPINNPredictResponse:
    """Run Week 1 PyTorch ThermalPINNNet forward pass T(x, y, z, t) and autograd PDE residual."""
    del container  # dependency retained for consistent router pattern
    solver_cfg = ConfigManager.get_instance().settings.solver
    device = ComputeDeviceRegistry.get_instance().device

    torch.manual_seed(42)
    net = ThermalPINNNet(
        in_features=4,
        hidden_layers=solver_cfg.hidden_layers,
        hidden_width=solver_cfg.hidden_width,
        base_temp_k=body.initial_temp_k,
        temp_scale_k=max(1.0, body.boundary_temp_k - body.initial_temp_k),
    ).to(device)
    net.eval()

    coords = torch.tensor(body.coords_xyzt, dtype=torch.float32, device=device)
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValidationError("Each coordinate must have 4 elements: [x, y, z, t].")
    loss_strategy = PhysicsLossFactory.create(body.pde_type)
    phys_params = {
        "thermal_diffusivity": torch.tensor(body.thermal_diffusivity, dtype=torch.float32, device=device),
    }

    with torch.no_grad():
        preds = net(coords).reshape(-1).cpu().tolist()
    residuals = loss_strategy.compute_pde_residual(net, coords, phys_params).detach().reshape(-1).cpu().tolist()
    mean_abs = sum(abs(r) for r in residuals) / max(1, len(residuals))

    arch = f"ThermalPINNNet(4 -> {' -> '.join([str(solver_cfg.hidden_width)] * solver_cfg.hidden_layers)} -> 1, Tanh)"
    return HeatPINNPredictResponse(
        pde_type=body.pde_type,
        device=str(device),
        architecture=arch,
        count=len(preds),
        predictions_k=[round(float(v), 4) for v in preds],
        pde_residuals=[round(float(r), 6) for r in residuals],
        mean_abs_residual=round(float(mean_abs), 6),
    )
