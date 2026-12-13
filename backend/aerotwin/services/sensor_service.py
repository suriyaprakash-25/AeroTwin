"""Sensor telemetry ingestion and synthetic thermocouple generator for Inverse Discovery."""

from __future__ import annotations

import csv
import io
import uuid
from typing import Optional

import numpy as np
import torch

from aerotwin.core.exceptions import ValidationError
from aerotwin.domain.interfaces import ArtifactStorePort
from aerotwin.repositories.database import utc_now_iso
from aerotwin.repositories.mesh_repository import SensorDatasetMetadata, SensorDatasetRepository
from aerotwin.services.mesh_service import MeshService

_REF_RHO_CP = 275.0


class SensorService:
    """Manages sparse thermocouple datasets used for Inverse Discovery PINN runs."""

    def __init__(
        self,
        sensor_repo: SensorDatasetRepository,
        artifact_store: ArtifactStorePort,
        mesh_service: MeshService,
    ) -> None:
        self._repo = sensor_repo
        self._store = artifact_store
        self._mesh_service = mesh_service

    def ingest_points(
        self,
        name: str,
        points: list[list[float]],
        noise_std_k: float = 0.0,
        true_conductivity_w_mk: Optional[float] = None,
    ) -> SensorDatasetMetadata:
        if len(points) < 4:
            raise ValidationError("Sensor dataset requires at least 4 (x, y, z, t, T) readings.")
        arr = np.asarray(points, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 5:
            raise ValidationError("Each sensor sample must have exactly 5 values: [x, y, z, t, temp_k].")
        return self._persist_array(name, arr, noise_std_k, true_conductivity_w_mk)

    def ingest_csv(
        self,
        name: str,
        csv_bytes: bytes,
        noise_std_k: float = 0.0,
        true_conductivity_w_mk: Optional[float] = None,
    ) -> SensorDatasetMetadata:
        try:
            text = csv_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError("Sensor CSV must be UTF-8 encoded.") from exc
        reader = csv.reader(io.StringIO(text))
        rows: list[list[float]] = []
        for idx, row in enumerate(reader):
            if not row:
                continue
            if idx == 0 and any(not self._is_float(cell) for cell in row[:5]):
                continue
            if len(row) < 5:
                raise ValidationError(f"CSV row {idx + 1} has fewer than 5 columns.")
            rows.append([float(row[i]) for i in range(5)])
        return self.ingest_points(name, rows, noise_std_k, true_conductivity_w_mk)

    def generate_synthetic_blade_sensors(
        self,
        name: str,
        mesh_id: str,
        sample_count: int = 120,
        time_window_sec: float = 10.0,
        initial_temp_k: float = 300.0,
        boundary_temp_k: float = 1150.0,
        true_conductivity_w_mk: float = 22.0,
        noise_std_k: float = 1.5,
    ) -> SensorDatasetMetadata:
        """Synthesize physics-consistent 3D transient heat readings on a turbine blade for Inverse Discovery."""
        parsed = self._mesh_service.load_parsed_mesh(mesh_id)
        rng = np.random.default_rng(seed=77)
        idx = rng.integers(0, len(parsed.vertices), size=sample_count)
        xyz = parsed.vertices[idx]
        t = rng.uniform(0.5, time_window_sec, size=(sample_count, 1)).astype(np.float32)

        alpha = true_conductivity_w_mk / _REF_RHO_CP
        r2 = np.sum(xyz**2, axis=1, keepdims=True)
        z_norm = np.clip((xyz[:, 2:3] + 1.0) * 0.5, 0.0, 1.0)
        delta_t = boundary_temp_k - initial_temp_k
        # Smooth analytical 3D diffusion-like solution obeying conductivity-scaled relaxation rate
        decay = np.exp(-alpha * (1.2 + 0.8 * r2) * t)
        temp = initial_temp_k + delta_t * (0.35 + 0.65 * z_norm) * (1.0 - decay)
        if noise_std_k > 0.0:
            temp = temp + rng.normal(0.0, noise_std_k, size=temp.shape).astype(np.float32)

        arr = np.hstack([xyz, t, temp]).astype(np.float32)
        return self._persist_array(name, arr, noise_std_k, true_conductivity_w_mk)

    def load_tensors(self, dataset_id: str) -> tuple[torch.Tensor, torch.Tensor, SensorDatasetMetadata]:
        meta = self._repo.get(dataset_id)
        raw = self._store.get_bytes(meta.artifact_key)
        with np.load(io.BytesIO(raw)) as data:
            arr = data["samples"].astype(np.float32)
        xyzt = torch.from_numpy(arr[:, :4])
        temp = torch.from_numpy(arr[:, 4:5])
        return xyzt, temp, meta

    def _persist_array(
        self,
        name: str,
        arr: np.ndarray,
        noise_std_k: float,
        true_conductivity_w_mk: Optional[float],
    ) -> SensorDatasetMetadata:
        dataset_id = f"sens_{uuid.uuid4().hex[:10]}"
        key = f"sensors/{dataset_id}/samples.npz"
        buf = io.BytesIO()
        np.savez_compressed(buf, samples=arr)
        self._store.put_bytes(key, buf.getvalue())
        meta = SensorDatasetMetadata(
            dataset_id=dataset_id,
            name=name,
            sample_count=int(arr.shape[0]),
            noise_std_k=float(noise_std_k),
            true_conductivity_w_mk=true_conductivity_w_mk,
            artifact_key=key,
            created_at=utc_now_iso(),
        )
        return self._repo.create(meta)

    @staticmethod
    def _is_float(val: str) -> bool:
        try:
            float(val)
            return True
        except ValueError:
            return False
