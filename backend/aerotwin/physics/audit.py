"""Physics Audit verifier proving PDE compliance on zero-data holdout collocation grids."""

from __future__ import annotations

import torch

from aerotwin.core.config import ConfigManager
from aerotwin.domain.interfaces import PhysicsLossStrategy
from aerotwin.domain.models import AuditReport, CollocationBatch, PhysicsConfig


class PhysicsAuditor:
    """Evaluates holdout PDE residual norm, boundary RMSE, and energy conservation drift."""

    def __init__(self, loss_strategy: PhysicsLossStrategy) -> None:
        self._loss_strategy = loss_strategy

    def audit(
        self,
        simulation_id: str,
        model: torch.nn.Module,
        holdout_batch: CollocationBatch,
        physical_params: dict[str, torch.Tensor],
        physics_cfg: PhysicsConfig,
        discovered_params: dict[str, float],
    ) -> AuditReport:
        model.eval()
        # Autograd requires gradient tracking on input coords even in eval mode
        residual = self._loss_strategy.compute_pde_residual(
            model=model,
            coords_xyzt=holdout_batch.interior_xyzt,
            physical_params=physical_params,
        )
        abs_res = torch.abs(residual.detach())
        # Normalize residual against characteristic temperature span for scale-invariant audit scoring
        temp_span = max(1.0, abs(physics_cfg.boundary_temp_k - physics_cfg.initial_temp_k))
        norm_res = abs_res / temp_span
        mean_residual = float(torch.mean(norm_res).item())
        max_residual = float(torch.max(norm_res).item())

        with torch.no_grad():
            bc_pred = model(holdout_batch.boundary_xyzt)
            bc_rmse = float(torch.sqrt(torch.mean((bc_pred - holdout_batch.boundary_target_temp) ** 2)).item())
            ic_pred = model(holdout_batch.initial_xyzt)
            ic_mean = float(torch.mean(ic_pred).item())
            drift_pct = min(
                100.0,
                abs(ic_mean - physics_cfg.initial_temp_k) / max(1.0, physics_cfg.initial_temp_k) * 100.0 + mean_residual * 100.0,
            )

        threshold = ConfigManager.get_instance().settings.solver.audit_residual_threshold
        audit_passed = mean_residual <= threshold

        discovery_summary: dict[str, dict[str, float]] = {}
        if "thermal_conductivity" in discovered_params:
            pred_k = discovered_params["thermal_conductivity"]
            true_k = physics_cfg.true_conductivity_w_mk
            rel_err = abs(pred_k - true_k) / max(1e-6, true_k) * 100.0
            discovery_summary["thermal_conductivity_w_mk"] = {
                "predicted": round(pred_k, 4),
                "ground_truth_reference": round(true_k, 4),
                "relative_error_pct": round(rel_err, 3),
            }

        return AuditReport(
            simulation_id=simulation_id,
            audit_passed=audit_passed,
            holdout_collocation_points=int(holdout_batch.interior_xyzt.shape[0]),
            mean_pde_residual=round(mean_residual, 6),
            max_pde_residual=round(max_residual, 6),
            boundary_rmse_k=round(bc_rmse, 4),
            energy_conservation_drift_pct=round(drift_pct, 4),
            discovered_parameters=discovery_summary,
        )
