"""Physics-based PDE loss strategies using PyTorch autograd (Strategy & Factory patterns)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F

from aerotwin.core.exceptions import ValidationError
from aerotwin.domain.enums import PDEType
from aerotwin.domain.interfaces import PhysicsLossStrategy

# Reference turbine nickel-superalloy volumetric heat capacity (rho * c_p) scaled to dimensionless domain units
_REF_RHO_CP = 275.0


def compute_first_derivatives(output: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Compute dT/d(x, y, z, t) via automatic differentiation."""
    grad = torch.autograd.grad(
        outputs=output,
        inputs=coords,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
    )[0]
    return grad


def compute_laplacian(grads_xyz: torch.Tensor, coords: torch.Tensor, spatial_dims: int) -> torch.Tensor:
    """Compute spatial Laplacian sum_{i=0}^{spatial_dims-1} d^2 T / d x_i^2."""
    laplacian = torch.zeros((coords.shape[0], 1), dtype=coords.dtype, device=coords.device)
    for dim_idx in range(spatial_dims):
        first_d = grads_xyz[:, dim_idx : dim_idx + 1]
        second_d = torch.autograd.grad(
            outputs=first_d,
            inputs=coords,
            grad_outputs=torch.ones_like(first_d),
            create_graph=True,
            retain_graph=True,
        )[0][:, dim_idx : dim_idx + 1]
        laplacian = laplacian + second_d
    return laplacian


class BaseHeatPhysicsLoss(ABC):
    """Shared base for heat-transfer PDE residual and boundary/initial loss terms."""

    def compute_boundary_loss(
        self,
        model: torch.nn.Module,
        bc_xyzt: torch.Tensor,
        target_temp: torch.Tensor,
    ) -> torch.Tensor:
        pred = model(bc_xyzt)
        return F.mse_loss(pred, target_temp)

    def compute_initial_loss(
        self,
        model: torch.nn.Module,
        ic_xyzt: torch.Tensor,
        target_temp: torch.Tensor,
    ) -> torch.Tensor:
        pred = model(ic_xyzt)
        return F.mse_loss(pred, target_temp)

    @staticmethod
    def _effective_diffusivity(physical_params: dict[str, torch.Tensor]) -> torch.Tensor:
        if "thermal_conductivity" in physical_params:
            return physical_params["thermal_conductivity"] / _REF_RHO_CP
        if "thermal_diffusivity" in physical_params:
            return physical_params["thermal_diffusivity"]
        raise ValidationError("Missing thermal_diffusivity or thermal_conductivity in physical_params.")

    @abstractmethod
    def compute_pde_residual(
        self,
        model: torch.nn.Module,
        coords_xyzt: torch.Tensor,
        physical_params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute point-wise PDE residual tensor of shape (N, 1)."""


class TransientHeat2DLoss(BaseHeatPhysicsLoss):
    """2D transient heat conduction PDE: dT/dt - alpha * (d2T/dx2 + d2T/dy2) = 0."""

    def compute_pde_residual(
        self,
        model: torch.nn.Module,
        coords_xyzt: torch.Tensor,
        physical_params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        coords = coords_xyzt.detach().requires_grad_(True)
        temp = model(coords)
        grads = compute_first_derivatives(temp, coords)
        d_t = grads[:, 3:4]
        laplacian = compute_laplacian(grads, coords, spatial_dims=2)
        alpha = self._effective_diffusivity(physical_params)
        return d_t - alpha * laplacian


class TransientHeat3DLoss(BaseHeatPhysicsLoss):
    """3D transient heat conduction PDE: dT/dt - alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2) = 0."""

    def compute_pde_residual(
        self,
        model: torch.nn.Module,
        coords_xyzt: torch.Tensor,
        physical_params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        coords = coords_xyzt.detach().requires_grad_(True)
        temp = model(coords)
        grads = compute_first_derivatives(temp, coords)
        d_t = grads[:, 3:4]
        laplacian = compute_laplacian(grads, coords, spatial_dims=3)
        alpha = self._effective_diffusivity(physical_params)
        return d_t - alpha * laplacian


class ConjugateNavierStokesHeatLoss(BaseHeatPhysicsLoss):
    """Advection-diffusion energy transport coupled with divergence-free turbine flow field."""

    _SWIRL_VELOCITY_SCALE = 0.15

    def compute_pde_residual(
        self,
        model: torch.nn.Module,
        coords_xyzt: torch.Tensor,
        physical_params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        coords = coords_xyzt.detach().requires_grad_(True)
        temp = model(coords)
        grads = compute_first_derivatives(temp, coords)
        d_x, d_y, d_z, d_t = grads[:, 0:1], grads[:, 1:2], grads[:, 2:3], grads[:, 3:4]
        # Divergence-free rotational + axial coolant flow velocity u=(u_x, u_y, u_z), div(u)=0
        u_x = -self._SWIRL_VELOCITY_SCALE * coords[:, 1:2]
        u_y = self._SWIRL_VELOCITY_SCALE * coords[:, 0:1]
        u_z = torch.full_like(d_z, self._SWIRL_VELOCITY_SCALE)
        advection = u_x * d_x + u_y * d_y + u_z * d_z
        laplacian = compute_laplacian(grads, coords, spatial_dims=3)
        alpha = self._effective_diffusivity(physical_params)
        return d_t + advection - alpha * laplacian


class PhysicsLossFactory:
    """Factory mapping PDEType enum to PhysicsLossStrategy."""

    _REGISTRY: dict[PDEType, type[PhysicsLossStrategy]] = {
        PDEType.HEAT_2D_TRANSIENT: TransientHeat2DLoss,
        PDEType.HEAT_3D_TRANSIENT: TransientHeat3DLoss,
        PDEType.CONJUGATE_NAVIER_STOKES_HEAT: ConjugateNavierStokesHeatLoss,
    }

    @classmethod
    def create(cls, pde_type: PDEType) -> PhysicsLossStrategy:
        loss_cls = cls._REGISTRY.get(pde_type)
        if loss_cls is None:
            raise ValidationError(f"Unsupported PDE type: '{pde_type}'.")
        return loss_cls()
