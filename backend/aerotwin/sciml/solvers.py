"""PINN Solvers (Template Method, Liskov Substitution, and Factory patterns)."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from aerotwin.core.config import ConfigManager
from aerotwin.core.device import ComputeDeviceRegistry
from aerotwin.core.exceptions import ValidationError
from aerotwin.domain.enums import SimulationMode, SolverBackend
from aerotwin.domain.interfaces import PhysicsLossStrategy, TrainingObserver
from aerotwin.domain.models import (
    CollocationBatch,
    PhysicsConfig,
    TrainingEpochMetrics,
    TrainingHyperparams,
    TrainingResult,
)
from aerotwin.sciml.networks import FourierFeaturePINNNet, ThermalPINNNet


class BasePINNSolver(ABC):
    """Template Method base for Forward and Inverse PINN solvers."""

    def __init__(
        self,
        loss_strategy: PhysicsLossStrategy,
        physics_cfg: PhysicsConfig,
        hyperparams: TrainingHyperparams,
        device_registry: Optional[ComputeDeviceRegistry] = None,
    ) -> None:
        self._loss_strategy = loss_strategy
        self._physics_cfg = physics_cfg
        self._hp = hyperparams
        self._device_reg = device_registry or ComputeDeviceRegistry.get_instance()
        self._device = self._device_reg.device
        self._model = self._build_network().to(self._device)
        self._physical_params = self._init_physical_params()

    @abstractmethod
    def _build_network(self) -> nn.Module:
        """Instantiate the neural surrogate architecture."""

    def _init_physical_params(self) -> dict[str, torch.Tensor]:
        return {
            "thermal_diffusivity": torch.tensor(
                self._physics_cfg.thermal_diffusivity,
                dtype=torch.float32,
                device=self._device,
            ),
            "thermal_conductivity": torch.tensor(
                self._physics_cfg.true_conductivity_w_mk,
                dtype=torch.float32,
                device=self._device,
            ),
        }

    def _trainable_parameters(self) -> list[torch.Tensor]:
        return list(self._model.parameters())

    def _current_physical_params(self) -> dict[str, torch.Tensor]:
        return self._physical_params

    def get_discovered_parameters(self) -> dict[str, float]:
        return {k: float(v.detach().cpu().item()) for k, v in self._current_physical_params().items()}

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def physical_params(self) -> dict[str, torch.Tensor]:
        return self._current_physical_params()

    def train(
        self,
        collocation: CollocationBatch,
        observers: list[TrainingObserver],
    ) -> TrainingResult:
        """Execute OOM-guarded PINN optimization loop and notify observers."""
        start_time = time.perf_counter()
        min_batch = ConfigManager.get_instance().settings.solver.min_batch_size

        def _run_with_batch(batch_size: int) -> list[TrainingEpochMetrics]:
            return self._execute_training_loop(collocation, batch_size, observers)

        history = self._device_reg.execute_with_oom_backoff(
            initial_batch_size=self._hp.batch_size,
            min_batch_size=min_batch,
            fn=_run_with_batch,
        )
        elapsed = time.perf_counter() - start_time
        final_loss = history[-1].loss_total if history else 0.0
        result = TrainingResult(
            final_loss=final_loss,
            elapsed_sec=elapsed,
            history=history,
            discovered_parameters=self.get_discovered_parameters(),
        )
        for obs in observers:
            obs.on_run_complete(result)
        return result

    def _execute_training_loop(
        self,
        collocation: CollocationBatch,
        batch_size: int,
        observers: list[TrainingObserver],
    ) -> list[TrainingEpochMetrics]:
        self._model.train()
        optimizer = torch.optim.Adam(self._trainable_parameters(), lr=self._hp.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self._hp.epochs))

        int_all = collocation.interior_xyzt.to(self._device)
        bc_xyzt = collocation.boundary_xyzt.to(self._device)
        bc_target = collocation.boundary_target_temp.to(self._device)
        ic_xyzt = collocation.initial_xyzt.to(self._device)
        ic_target = collocation.initial_target_temp.to(self._device)
        s_xyzt = collocation.sensor_xyzt.to(self._device) if collocation.sensor_xyzt is not None else None
        s_temp = collocation.sensor_temp.to(self._device) if collocation.sensor_temp is not None else None

        n_int = int_all.shape[0]
        temp_span = max(1.0, abs(self._physics_cfg.boundary_temp_k - self._physics_cfg.initial_temp_k))
        scale_sq = temp_span * temp_span
        weights = self._hp.loss_weights
        history: list[TrainingEpochMetrics] = []

        for epoch in range(1, self._hp.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            if n_int > batch_size:
                idx = torch.randint(0, n_int, (batch_size,), device=self._device)
                int_batch = int_all[idx]
            else:
                int_batch = int_all

            phys_params = self._current_physical_params()
            residual = self._loss_strategy.compute_pde_residual(self._model, int_batch, phys_params)
            loss_pde = torch.mean(residual**2) / scale_sq
            loss_bc = self._loss_strategy.compute_boundary_loss(self._model, bc_xyzt, bc_target) / scale_sq
            loss_ic = self._loss_strategy.compute_initial_loss(self._model, ic_xyzt, ic_target) / scale_sq

            if s_xyzt is not None and s_temp is not None and len(s_xyzt) > 0:
                loss_data = F.mse_loss(self._model(s_xyzt), s_temp) / scale_sq
            else:
                loss_data = torch.zeros((), dtype=torch.float32, device=self._device)

            total_loss = (
                weights.pde * loss_pde
                + weights.bc * loss_bc
                + weights.ic * loss_ic
                + weights.data * loss_data
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self._trainable_parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            metrics = TrainingEpochMetrics(
                epoch=epoch,
                total_epochs=self._hp.epochs,
                loss_total=float(total_loss.detach().item()),
                loss_pde=float(loss_pde.detach().item()),
                loss_bc=float(loss_bc.detach().item()),
                loss_ic=float(loss_ic.detach().item()),
                loss_data=float(loss_data.detach().item()),
                discovered_params=self.get_discovered_parameters(),
            )
            history.append(metrics)
            for obs in observers:
                obs.on_epoch_end(metrics, self._model, phys_params)

        return history

    def predict(self, coords_xyzt: torch.Tensor) -> torch.Tensor:
        """Predict scalar temperatures in Kelvin in chunks to avoid OOM on large meshes."""
        self._model.eval()
        chunk_size = max(ConfigManager.get_instance().settings.solver.min_batch_size, self._hp.batch_size)
        outputs: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, coords_xyzt.shape[0], chunk_size):
                batch = coords_xyzt[start : start + chunk_size].to(self._device)
                outputs.append(self._model(batch).cpu())
        return torch.cat(outputs, dim=0)


class PyTorchHeatPINNSolver(BasePINNSolver):
    """Forward PINN solver using pure PyTorch ThermalPINNNet / FourierFeaturePINNNet."""

    def _build_network(self) -> nn.Module:
        temp_span = max(1.0, self._physics_cfg.boundary_temp_k - self._physics_cfg.initial_temp_k)
        if self._hp.use_fourier_features:
            return FourierFeaturePINNNet(
                in_features=4,
                hidden_layers=self._hp.hidden_layers,
                hidden_width=self._hp.hidden_width,
                base_temp_k=self._physics_cfg.initial_temp_k,
                temp_scale_k=temp_span,
            )
        return ThermalPINNNet(
            in_features=4,
            hidden_layers=self._hp.hidden_layers,
            hidden_width=self._hp.hidden_width,
            base_temp_k=self._physics_cfg.initial_temp_k,
            temp_scale_k=temp_span,
        )


class DeepXDEHeatPINNSolver(BasePINNSolver):
    """Forward PINN solver backed by DeepXDE's FNN architecture on PyTorch backend."""

    def _build_network(self) -> nn.Module:
        os.environ.setdefault("DDE_BACKEND", "pytorch")
        import deepxde as dde  # noqa: PLC0415 - delayed import after enforcing DDE_BACKEND=pytorch

        layer_sizes = [4] + [self._hp.hidden_width] * self._hp.hidden_layers + [1]
        fnn = dde.nn.FNN(layer_sizes, "tanh", "Glorot normal")
        base_temp = float(self._physics_cfg.initial_temp_k)
        temp_span = float(max(1.0, self._physics_cfg.boundary_temp_k - self._physics_cfg.initial_temp_k))

        class _ScaledDeepXDEWrapper(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return base_temp + temp_span * self.inner(x)

        return _ScaledDeepXDEWrapper(fnn)


class InverseHeatPINNSolver(PyTorchHeatPINNSolver):
    """Inverse Discovery PINN jointly inferring thermal conductivity k from sparse sensor data."""

    def _init_physical_params(self) -> dict[str, torch.Tensor]:
        # Start from an intentionally perturbed initial guess (~60% of reference) to verify true discovery
        init_guess = max(1.0, self._physics_cfg.true_conductivity_w_mk * 0.65)
        raw_init = torch.log(torch.expm1(torch.tensor(init_guess, dtype=torch.float32, device=self._device)))
        self._raw_conductivity = nn.Parameter(raw_init)
        return self._current_physical_params()

    def _trainable_parameters(self) -> list[torch.Tensor]:
        return list(self._model.parameters()) + [self._raw_conductivity]

    def _current_physical_params(self) -> dict[str, torch.Tensor]:
        # Softplus ensures thermal conductivity k remains strictly positive
        k_val = F.softplus(self._raw_conductivity) + 0.1
        return {"thermal_conductivity": k_val}


class PDESolverFactory:
    """Factory creating the appropriate PINN solver based on SimulationMode and SolverBackend."""

    @staticmethod
    def create(
        mode: SimulationMode,
        backend: SolverBackend,
        loss_strategy: PhysicsLossStrategy,
        physics_cfg: PhysicsConfig,
        hyperparams: TrainingHyperparams,
        device_registry: Optional[ComputeDeviceRegistry] = None,
    ) -> BasePINNSolver:
        if mode == SimulationMode.INVERSE:
            return InverseHeatPINNSolver(loss_strategy, physics_cfg, hyperparams, device_registry)
        if backend == SolverBackend.DEEPXDE_PYTORCH:
            return DeepXDEHeatPINNSolver(loss_strategy, physics_cfg, hyperparams, device_registry)
        if backend == SolverBackend.PYTORCH_PINN:
            return PyTorchHeatPINNSolver(loss_strategy, physics_cfg, hyperparams, device_registry)
        raise ValidationError(f"Unsupported solver configuration: mode={mode}, backend={backend}.")
