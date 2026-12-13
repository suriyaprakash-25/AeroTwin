"""Week 1 Unit Tests: 2D/3D Heat PDE analytical residuals, PyTorch ThermalPINNNet, Singletons, and Factories."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from aerotwin.core.config import ConfigManager
from aerotwin.core.device import ComputeDeviceRegistry
from aerotwin.domain.enums import PDEType
from aerotwin.physics.losses import PhysicsLossFactory
from aerotwin.sciml.networks import ThermalPINNNet


class _AnalyticalHeat2D(nn.Module):
    """Exact solution T(x,y,t) = sin(pi*x)*sin(pi*y)*exp(-2*pi^2*alpha*t)."""

    def __init__(self, alpha: float) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        x, y, t = xyzt[:, 0:1], xyzt[:, 1:2], xyzt[:, 3:4]
        return torch.sin(math.pi * x) * torch.sin(math.pi * y) * torch.exp(-2.0 * (math.pi**2) * self.alpha * t)


class _AnalyticalHeat3D(nn.Module):
    """Exact solution T(x,y,z,t) = sin(pi*x)*sin(pi*y)*sin(pi*z)*exp(-3*pi^2*alpha*t)."""

    def __init__(self, alpha: float) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        x, y, z, t = xyzt[:, 0:1], xyzt[:, 1:2], xyzt[:, 2:3], xyzt[:, 3:4]
        return (
            torch.sin(math.pi * x)
            * torch.sin(math.pi * y)
            * torch.sin(math.pi * z)
            * torch.exp(-3.0 * (math.pi**2) * self.alpha * t)
        )


def test_singletons_return_identical_instances(isolated_config: ConfigManager) -> None:
    assert ConfigManager.get_instance() is isolated_config
    assert ComputeDeviceRegistry.get_instance() is ComputeDeviceRegistry.get_instance()
    assert str(ComputeDeviceRegistry.get_instance().device) == "cpu"


def test_2d_heat_equation_residual_is_zero_on_analytical_solution() -> None:
    alpha = 0.08
    strategy = PhysicsLossFactory.create(PDEType.HEAT_2D_TRANSIENT)
    coords = torch.tensor([[0.25, 0.35, 0.0, 0.5], [-0.4, 0.6, 0.1, 1.2]], dtype=torch.float32)
    residual = strategy.compute_pde_residual(
        _AnalyticalHeat2D(alpha),
        coords,
        {"thermal_diffusivity": torch.tensor(alpha, dtype=torch.float32)},
    )
    assert torch.max(torch.abs(residual)).item() < 1e-5


def test_3d_heat_equation_residual_is_zero_on_analytical_solution() -> None:
    alpha = 0.12
    strategy = PhysicsLossFactory.create(PDEType.HEAT_3D_TRANSIENT)
    coords = torch.tensor([[0.25, 0.35, -0.2, 0.4], [-0.3, 0.5, 0.4, 1.1]], dtype=torch.float32)
    residual = strategy.compute_pde_residual(
        _AnalyticalHeat3D(alpha),
        coords,
        {"thermal_diffusivity": torch.tensor(alpha, dtype=torch.float32)},
    )
    assert torch.max(torch.abs(residual)).item() < 1e-5


def test_thermal_pinn_net_predicts_temperature_and_supports_autograd() -> None:
    net = ThermalPINNNet(in_features=4, hidden_layers=3, hidden_width=32, base_temp_k=300.0, temp_scale_k=850.0)
    coords = torch.rand((16, 4), dtype=torch.float32)
    temps = net(coords)
    assert temps.shape == (16, 1)
    assert torch.all(torch.isfinite(temps))

    strategy = PhysicsLossFactory.create(PDEType.HEAT_3D_TRANSIENT)
    res = strategy.compute_pde_residual(net, coords, {"thermal_diffusivity": torch.tensor(0.08)})
    assert res.shape == (16, 1)
    assert torch.all(torch.isfinite(res))
