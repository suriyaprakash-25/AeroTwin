"""Collocation sampling strategies (Strategy & Factory patterns)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch
from scipy.stats import qmc

from aerotwin.core.exceptions import ValidationError
from aerotwin.domain.enums import SamplingStrategyType
from aerotwin.domain.interfaces import CollocationSampler
from aerotwin.domain.models import CollocationBatch, ParsedMesh, PhysicsConfig, SamplingConfig


class BaseCollocationSampler(ABC):
    """Template Method base sharing boundary, initial, and spatial mapping logic."""

    def sample(
        self,
        mesh: ParsedMesh,
        sampling_cfg: SamplingConfig,
        physics_cfg: PhysicsConfig,
        sensor_xyzt: Optional[torch.Tensor] = None,
        sensor_temp: Optional[torch.Tensor] = None,
    ) -> CollocationBatch:
        unit_interior = self._generate_unit_hypercube(sampling_cfg.interior_points, dim=4, seed=42)
        min_c = np.asarray(mesh.bounds.min_corner, dtype=np.float32)
        max_c = np.asarray(mesh.bounds.max_corner, dtype=np.float32)

        spatial = min_c + unit_interior[:, :3] * (max_c - min_c)
        times = unit_interior[:, 3:4] * np.float32(physics_cfg.time_window_sec)
        interior_xyzt = torch.from_numpy(np.hstack([spatial, times]).astype(np.float32))

        boundary_xyzt, boundary_target = self._sample_boundary(mesh, sampling_cfg.boundary_points, physics_cfg)
        initial_xyzt, initial_target = self._sample_initial(mesh, sampling_cfg.initial_points, physics_cfg)

        return CollocationBatch(
            interior_xyzt=interior_xyzt,
            boundary_xyzt=boundary_xyzt,
            boundary_target_temp=boundary_target,
            initial_xyzt=initial_xyzt,
            initial_target_temp=initial_target,
            sensor_xyzt=sensor_xyzt,
            sensor_temp=sensor_temp,
        )

    @abstractmethod
    def _generate_unit_hypercube(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        """Return array of shape (n_points, dim) in [0, 1]^dim."""

    @staticmethod
    def _sample_boundary(
        mesh: ParsedMesh,
        n_points: int,
        physics_cfg: PhysicsConfig,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed=101)
        verts = mesh.vertices
        idx = rng.integers(0, len(verts), size=n_points)
        bc_xyz = verts[idx]
        bc_t = rng.uniform(0.0, physics_cfg.time_window_sec, size=(n_points, 1)).astype(np.float32)
        # Leading-edge / tip heated boundary profile: hotter near z >= 0 (tip/leading edge), cooler at root z < 0
        z_norm = np.clip((bc_xyz[:, 2:3] + 1.0) * 0.5, 0.0, 1.0)
        delta_t = physics_cfg.boundary_temp_k - physics_cfg.initial_temp_k
        ramp = 1.0 - np.exp(-bc_t / max(0.5, 0.25 * physics_cfg.time_window_sec))
        target_temp = physics_cfg.initial_temp_k + delta_t * (0.35 + 0.65 * z_norm) * ramp
        bc_xyzt = torch.from_numpy(np.hstack([bc_xyz, bc_t]).astype(np.float32))
        return bc_xyzt, torch.from_numpy(target_temp.astype(np.float32))

    @staticmethod
    def _sample_initial(
        mesh: ParsedMesh,
        n_points: int,
        physics_cfg: PhysicsConfig,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed=202)
        min_c = np.asarray(mesh.bounds.min_corner, dtype=np.float32)
        max_c = np.asarray(mesh.bounds.max_corner, dtype=np.float32)
        ic_xyz = rng.uniform(min_c, max_c, size=(n_points, 3)).astype(np.float32)
        ic_t = np.zeros((n_points, 1), dtype=np.float32)
        ic_xyzt = torch.from_numpy(np.hstack([ic_xyz, ic_t]).astype(np.float32))
        ic_target = torch.full((n_points, 1), float(physics_cfg.initial_temp_k), dtype=torch.float32)
        return ic_xyzt, ic_target


class UniformSampler(BaseCollocationSampler):
    """Pseudo-random uniform collocation sampling."""

    def _generate_unit_hypercube(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed=seed)
        return rng.uniform(0.0, 1.0, size=(n_points, dim)).astype(np.float32)


class LHSSampler(BaseCollocationSampler):
    """Latin Hypercube Sampling for stratified domain coverage."""

    def _generate_unit_hypercube(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        sampler = qmc.LatinHypercube(d=dim, seed=seed)
        return sampler.random(n=n_points).astype(np.float32)


class SobolSampler(BaseCollocationSampler):
    """Low-discrepancy Sobol quasi-random sampling."""

    def _generate_unit_hypercube(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        engine = torch.quasirandom.SobolEngine(dimension=dim, scramble=True, seed=seed)
        return engine.draw(n_points).numpy().astype(np.float32)


class RARSampler(SobolSampler):
    """Residual-based Adaptive Refinement sampler (Sobol base + dense focal hotspot cluster)."""

    def _generate_unit_hypercube(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        base_n = max(1, int(n_points * 0.75))
        focus_n = n_points - base_n
        base = super()._generate_unit_hypercube(base_n, dim, seed)
        rng = np.random.default_rng(seed=seed + 7)
        # Concentrate refinement points near high-gradient leading edge & blade tip
        focus = np.clip(rng.normal(loc=0.72, scale=0.18, size=(focus_n, dim)), 0.0, 1.0).astype(np.float32)
        return np.vstack([base, focus])


class CollocationSamplerFactory:
    """Factory creating CollocationSampler implementations by strategy type."""

    _REGISTRY: dict[SamplingStrategyType, type[CollocationSampler]] = {
        SamplingStrategyType.UNIFORM: UniformSampler,
        SamplingStrategyType.LHS: LHSSampler,
        SamplingStrategyType.SOBOL: SobolSampler,
        SamplingStrategyType.RAR: RARSampler,
    }

    @classmethod
    def create(cls, strategy: SamplingStrategyType) -> CollocationSampler:
        sampler_cls = cls._REGISTRY.get(strategy)
        if sampler_cls is None:
            raise ValidationError(f"Unsupported sampling strategy: '{strategy}'.")
        return sampler_cls()
