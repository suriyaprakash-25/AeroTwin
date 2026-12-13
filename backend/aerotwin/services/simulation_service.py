"""Simulation orchestration service: async training, 10s playback frames, audit, and benchmarks."""

from __future__ import annotations

import io
import json
import time
import uuid
from dataclasses import asdict
from typing import Optional

import numpy as np
import torch

from aerotwin.core.cache import CachePort
from aerotwin.core.config import ConfigManager
from aerotwin.core.device import ComputeDeviceRegistry
from aerotwin.core.exceptions import PhysicsDivergenceError, ResourceNotFoundError, ValidationError
from aerotwin.core.messaging import PubSubPort, TaskQueuePort
from aerotwin.domain.enums import (
    JobStatus,
    PDEType,
    SamplingStrategyType,
    SimulationMode,
    SolverBackend,
)
from aerotwin.domain.interfaces import ArtifactStorePort, TrainingObserver
from aerotwin.domain.models import (
    AuditReport,
    BenchmarkComparison,
    JobRecord,
    LossWeights,
    ParsedMesh,
    PhysicsConfig,
    SamplingConfig,
    SimulationRecord,
    TrainingHyperparams,
)
from aerotwin.meshing.samplers import CollocationSamplerFactory
from aerotwin.physics.audit import PhysicsAuditor
from aerotwin.physics.benchmarks import CFDBenchmarkComparator
from aerotwin.physics.losses import PhysicsLossFactory
from aerotwin.repositories.database import utc_now_iso
from aerotwin.repositories.simulation_repository import (
    AuditRepository,
    BenchmarkRepository,
    JobRepository,
    SimulationRepository,
)
from aerotwin.sciml.observers import (
    CheckpointObserver,
    DivergenceGuardObserver,
    WebSocketTelemetryObserver,
)
from aerotwin.sciml.solvers import BasePINNSolver, PDESolverFactory
from aerotwin.services.mesh_service import MeshService
from aerotwin.services.sensor_service import SensorService


class SimulationService:
    """Orchestrates Forward/Inverse PINN training, Digital Twin frame caching, Physics Audit, and Benchmarks."""

    def __init__(
        self,
        sim_repo: SimulationRepository,
        job_repo: JobRepository,
        audit_repo: AuditRepository,
        benchmark_repo: BenchmarkRepository,
        mesh_service: MeshService,
        sensor_service: SensorService,
        artifact_store: ArtifactStorePort,
        cache: CachePort,
        task_queue: TaskQueuePort,
        pubsub: PubSubPort,
    ) -> None:
        self._sim_repo = sim_repo
        self._job_repo = job_repo
        self._audit_repo = audit_repo
        self._benchmark_repo = benchmark_repo
        self._mesh_service = mesh_service
        self._sensor_service = sensor_service
        self._store = artifact_store
        self._cache = cache
        self._queue = task_queue
        self._pubsub = pubsub

    def launch_simulation(
        self,
        name: str,
        mesh_id: str,
        mode: SimulationMode,
        sampling_cfg: SamplingConfig,
        physics_cfg: PhysicsConfig,
        hyperparams: TrainingHyperparams,
        idempotency_key: Optional[str] = None,
    ) -> tuple[SimulationRecord, JobRecord]:
        if idempotency_key:
            existing = self._sim_repo.get_by_idempotency_key(idempotency_key)
            if existing is not None:
                job = self._find_latest_job_for_sim(existing.simulation_id)
                return existing, job

        # Validate mesh exists before queuing compute
        self._mesh_service.get_mesh(mesh_id)
        if mode == SimulationMode.INVERSE and not physics_cfg.sensor_dataset_id:
            # Automatically provision noisy synthetic blade sensor dataset if caller omitted one
            synth = self._sensor_service.generate_synthetic_blade_sensors(
                name=f"{name}-auto-sensors",
                mesh_id=mesh_id,
                time_window_sec=physics_cfg.time_window_sec,
                initial_temp_k=physics_cfg.initial_temp_k,
                boundary_temp_k=physics_cfg.boundary_temp_k,
                true_conductivity_w_mk=physics_cfg.true_conductivity_w_mk,
            )
            physics_cfg = PhysicsConfig(
                pde_type=physics_cfg.pde_type,
                time_window_sec=physics_cfg.time_window_sec,
                initial_temp_k=physics_cfg.initial_temp_k,
                boundary_temp_k=physics_cfg.boundary_temp_k,
                thermal_diffusivity=physics_cfg.thermal_diffusivity,
                true_conductivity_w_mk=physics_cfg.true_conductivity_w_mk,
                sensor_dataset_id=synth.dataset_id,
                discover_parameters=physics_cfg.discover_parameters or ("thermal_conductivity",),
            )

        now = utc_now_iso()
        sim_id = f"sim_{uuid.uuid4().hex[:10]}"
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        config_payload: dict[str, object] = {
            "sampling": {**asdict(sampling_cfg), "strategy": sampling_cfg.strategy.value},
            "physics": {**asdict(physics_cfg), "pde_type": physics_cfg.pde_type.value},
            "training": {
                **asdict(hyperparams),
                "backend": hyperparams.backend.value,
                "loss_weights": asdict(hyperparams.loss_weights),
            },
        }
        sim_rec = SimulationRecord(
            simulation_id=sim_id,
            name=name,
            mesh_id=mesh_id,
            mode=mode,
            status=JobStatus.QUEUED,
            pde_type=physics_cfg.pde_type,
            backend=hyperparams.backend,
            config_json=config_payload,
            created_at=now,
            updated_at=now,
        )
        job_rec = JobRecord(
            job_id=job_id,
            simulation_id=sim_id,
            status=JobStatus.QUEUED,
            current_epoch=0,
            total_epochs=hyperparams.epochs,
            latest_loss=None,
            created_at=now,
            updated_at=now,
        )
        self._sim_repo.create(sim_rec, idempotency_key=idempotency_key)
        self._job_repo.create(job_rec)

        self._queue.enqueue(
            job_id=job_id,
            task_name="pinn.train_and_evaluate",
            fn=lambda: self._execute_simulation_pipeline(
                sim_id=sim_id,
                job_id=job_id,
                mesh_id=mesh_id,
                mode=mode,
                sampling_cfg=sampling_cfg,
                physics_cfg=physics_cfg,
                hyperparams=hyperparams,
            ),
        )
        return sim_rec, job_rec

    def _execute_simulation_pipeline(
        self,
        sim_id: str,
        job_id: str,
        mesh_id: str,
        mode: SimulationMode,
        sampling_cfg: SamplingConfig,
        physics_cfg: PhysicsConfig,
        hyperparams: TrainingHyperparams,
    ) -> None:
        self._sim_repo.update_state(sim_id, JobStatus.RUNNING)
        self._job_repo.update_progress(job_id, JobStatus.RUNNING, current_epoch=0)

        try:
            mesh = self._mesh_service.load_parsed_mesh(mesh_id)
            sensor_xyzt: Optional[torch.Tensor] = None
            sensor_temp: Optional[torch.Tensor] = None
            if physics_cfg.sensor_dataset_id:
                sensor_xyzt, sensor_temp, _ = self._sensor_service.load_tensors(physics_cfg.sensor_dataset_id)

            sampler = CollocationSamplerFactory.create(sampling_cfg.strategy)
            collocation = sampler.sample(
                mesh=mesh,
                sampling_cfg=sampling_cfg,
                physics_cfg=physics_cfg,
                sensor_xyzt=sensor_xyzt,
                sensor_temp=sensor_temp,
            )

            loss_strategy = PhysicsLossFactory.create(physics_cfg.pde_type)
            solver = PDESolverFactory.create(
                mode=mode,
                backend=hyperparams.backend,
                loss_strategy=loss_strategy,
                physics_cfg=physics_cfg,
                hyperparams=hyperparams,
            )

            ws_observer = WebSocketTelemetryObserver(
                job_id=job_id,
                simulation_id=sim_id,
                pubsub=self._pubsub,
                job_repo=self._job_repo,
                emit_interval=max(1, hyperparams.epochs // 25),
            )
            ckpt_interval = ConfigManager.get_instance().settings.solver.checkpoint_interval_epochs
            ckpt_observer = CheckpointObserver(
                simulation_id=sim_id,
                artifact_store=self._store,
                interval_epochs=min(ckpt_interval, max(1, hyperparams.epochs)),
            )
            observers: list[TrainingObserver] = [
                DivergenceGuardObserver(),
                ckpt_observer,
                ws_observer,
            ]

            result = solver.train(collocation=collocation, observers=observers)
            ckpt_key = ckpt_observer.save_now(hyperparams.epochs, solver.model, solver.physical_params)

            # Holdout zero-data Physics Audit
            holdout_n = min(
                ConfigManager.get_instance().settings.solver.audit_holdout_points,
                max(256, sampling_cfg.interior_points // 2),
            )
            holdout_cfg = SamplingConfig(
                strategy=SamplingStrategyType.UNIFORM,
                interior_points=holdout_n,
                boundary_points=max(128, sampling_cfg.boundary_points // 2),
                initial_points=max(128, sampling_cfg.initial_points // 2),
            )
            holdout_batch = sampler.sample(mesh=mesh, sampling_cfg=holdout_cfg, physics_cfg=physics_cfg)
            auditor = PhysicsAuditor(loss_strategy=loss_strategy)
            audit_report = auditor.audit(
                simulation_id=sim_id,
                model=solver.model,
                holdout_batch=holdout_batch,
                physical_params=solver.physical_params,
                physics_cfg=physics_cfg,
                discovered_params=result.discovered_parameters,
            )
            self._audit_repo.save(audit_report)

            # Generate 10s Digital Twin Float32 playback frame matrix & measure single-frame inference latency
            frames_key, single_frame_ms = self._precompute_playback_frames(
                sim_id=sim_id,
                solver=solver,
                mesh=mesh,
                time_window_sec=physics_cfg.time_window_sec,
            )

            total_colloc = (
                sampling_cfg.interior_points + sampling_cfg.boundary_points + sampling_cfg.initial_points
            )
            benchmark = CFDBenchmarkComparator.compare(
                simulation_id=sim_id,
                pinn_training_sec=result.elapsed_sec,
                pinn_inference_ms=single_frame_ms,
                collocation_points=total_colloc,
                audit_report=audit_report,
                device_used=str(ComputeDeviceRegistry.get_instance().device),
            )
            self._benchmark_repo.save(benchmark)

            self._sim_repo.update_state(
                simulation_id=sim_id,
                status=JobStatus.COMPLETED,
                discovered_params=result.discovered_parameters,
                checkpoint_key=ckpt_key,
                frames_key=frames_key,
            )
            self._job_repo.update_progress(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                current_epoch=hyperparams.epochs,
                latest_loss=result.final_loss,
                history=ws_observer.history,
            )
        except PhysicsDivergenceError as exc:
            self._fail_job(sim_id, job_id, JobStatus.FAILED_DIVERGED, exc.detail)
        except Exception as exc:  # noqa: BLE001
            self._fail_job(sim_id, job_id, JobStatus.FAILED, str(exc))

    def _fail_job(self, sim_id: str, job_id: str, status: JobStatus, message: str) -> None:
        self._sim_repo.update_state(sim_id, status=status, error_message=message)
        self._job_repo.update_progress(job_id, status=status, error_message=message)
        self._pubsub.publish(
            f"job.{job_id}",
            {"event": "failed", "job_id": job_id, "simulation_id": sim_id, "status": status.value, "error": message},
        )

    def _precompute_playback_frames(
        self,
        sim_id: str,
        solver: BasePINNSolver,
        mesh: ParsedMesh,
        time_window_sec: float,
    ) -> tuple[str, float]:
        fps = ConfigManager.get_instance().settings.solver.default_playback_fps
        num_frames = max(2, int(round(time_window_sec * fps)) + 1)
        times = np.linspace(0.0, time_window_sec, num_frames, dtype=np.float32)
        n_verts = len(mesh.vertices)
        frames = np.empty((num_frames, n_verts), dtype=np.float32)

        first_frame_ms = 0.0
        for idx, t_val in enumerate(times):
            t_col = np.full((n_verts, 1), float(t_val), dtype=np.float32)
            coords = torch.from_numpy(np.hstack([mesh.vertices, t_col]).astype(np.float32))
            t0 = time.perf_counter()
            pred = solver.predict(coords).numpy().reshape(-1).astype(np.float32)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if idx == 0:
                first_frame_ms = elapsed_ms
            frames[idx] = pred

        buf = io.BytesIO()
        np.savez_compressed(buf, frames=frames, times=times)
        key = f"frames/{sim_id}/playback.npz"
        self._store.put_bytes(key, buf.getvalue())

        ttl = ConfigManager.get_instance().settings.cache_ttl_seconds
        self._cache.set(f"sim:{sim_id}:playback", buf.getvalue(), ttl_seconds=ttl)
        return key, first_frame_ms

    def get_simulation(self, simulation_id: str) -> SimulationRecord:
        return self._sim_repo.get(simulation_id)

    def list_simulations(
        self,
        limit: int = 20,
        offset: int = 0,
        mode: Optional[SimulationMode] = None,
    ) -> list[SimulationRecord]:
        return self._sim_repo.list_simulations(limit=limit, offset=offset, mode=mode)

    def delete_simulation(self, simulation_id: str) -> None:
        rec = self._sim_repo.delete(simulation_id)
        if rec.checkpoint_key:
            self._store.delete(rec.checkpoint_key)
        if rec.frames_key:
            self._store.delete(rec.frames_key)
        self._cache.delete(f"sim:{simulation_id}:playback")

    def get_job(self, job_id: str) -> JobRecord:
        return self._job_repo.get(job_id)

    def get_job_history(self, job_id: str) -> list[dict[str, object]]:
        return self._job_repo.get_history(job_id)

    def get_simulation_history(self, simulation_id: str) -> list[dict[str, object]]:
        self._sim_repo.get(simulation_id)
        return self._job_repo.get_history_by_simulation(simulation_id)

    def get_physics_audit(self, simulation_id: str) -> AuditReport:
        return self._audit_repo.get(simulation_id)

    def get_benchmarks(self, simulation_id: str) -> BenchmarkComparison:
        return self._benchmark_repo.get(simulation_id)

    def get_playback_frames(
        self,
        simulation_id: str,
        t_start: float = 0.0,
        t_end: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        sim = self._sim_repo.get(simulation_id)
        if sim.status != JobStatus.COMPLETED or not sim.frames_key:
            raise ResourceNotFoundError(f"Playback frames are not ready for simulation '{simulation_id}'.")

        cache_key = f"sim:{simulation_id}:playback"
        raw = self._cache.get(cache_key)
        if raw is None:
            raw = self._store.get_bytes(sim.frames_key)
            ttl = ConfigManager.get_instance().settings.cache_ttl_seconds
            self._cache.set(cache_key, raw, ttl_seconds=ttl)

        with np.load(io.BytesIO(raw)) as data:
            frames = data["frames"].astype(np.float32)
            times = data["times"].astype(np.float32)

        mask = (times >= t_start - 1e-6) & (times <= t_end + 1e-6)
        if not np.any(mask):
            raise ValidationError(f"No playback frames exist in time range [{t_start}, {t_end}].")
        return times[mask], frames[mask]

    def infer_points(self, simulation_id: str, coords_xyzt: list[list[float]]) -> list[float]:
        sim = self._sim_repo.get(simulation_id)
        if sim.status != JobStatus.COMPLETED or not sim.checkpoint_key:
            raise ValidationError(f"Simulation '{simulation_id}' has no trained checkpoint yet.")
        if not coords_xyzt:
            raise ValidationError("Inference query requires at least one [x, y, z, t] coordinate.")

        cfg = sim.config_json
        phys_raw = cfg["physics"]
        train_raw = cfg["training"]
        assert isinstance(phys_raw, dict) and isinstance(train_raw, dict)

        physics_cfg = PhysicsConfig(
            pde_type=PDEType(str(phys_raw["pde_type"])),
            time_window_sec=float(phys_raw["time_window_sec"]),
            initial_temp_k=float(phys_raw["initial_temp_k"]),
            boundary_temp_k=float(phys_raw["boundary_temp_k"]),
            thermal_diffusivity=float(phys_raw["thermal_diffusivity"]),
            true_conductivity_w_mk=float(phys_raw["true_conductivity_w_mk"]),
        )
        lw_raw = train_raw["loss_weights"]
        assert isinstance(lw_raw, dict)
        hyperparams = TrainingHyperparams(
            backend=SolverBackend(str(train_raw["backend"])),
            epochs=int(train_raw["epochs"]),
            batch_size=int(train_raw["batch_size"]),
            learning_rate=float(train_raw["learning_rate"]),
            hidden_layers=int(train_raw["hidden_layers"]),
            hidden_width=int(train_raw["hidden_width"]),
            use_fourier_features=bool(train_raw.get("use_fourier_features", False)),
            loss_weights=LossWeights(**{k: float(v) for k, v in lw_raw.items()}),
        )
        solver = PDESolverFactory.create(
            mode=sim.mode,
            backend=sim.backend,
            loss_strategy=PhysicsLossFactory.create(sim.pde_type),
            physics_cfg=physics_cfg,
            hyperparams=hyperparams,
        )
        ckpt_bytes = self._store.get_bytes(sim.checkpoint_key)
        state = torch.load(io.BytesIO(ckpt_bytes), map_location=ComputeDeviceRegistry.get_instance().device, weights_only=True)
        solver.model.load_state_dict(state["model_state_dict"])

        tensor_coords = torch.tensor(coords_xyzt, dtype=torch.float32)
        if tensor_coords.ndim != 2 or tensor_coords.shape[1] != 4:
            raise ValidationError("Each coordinate must have 4 elements: [x, y, z, t].")
        preds = solver.predict(tensor_coords).numpy().reshape(-1)
        return [round(float(v), 4) for v in preds]

    def _find_latest_job_for_sim(self, simulation_id: str) -> JobRecord:
        history = self._job_repo.get_history_by_simulation(simulation_id)
        sim = self._sim_repo.get(simulation_id)
        return JobRecord(
            job_id=f"idempotent-{simulation_id}",
            simulation_id=simulation_id,
            status=sim.status,
            current_epoch=int(history[-1]["epoch"]) if history else 0,
            total_epochs=int(sim.config_json["training"]["epochs"]) if isinstance(sim.config_json.get("training"), dict) else 0,
            latest_loss=float(history[-1]["loss_total"]) if history else None,
            created_at=sim.created_at,
            updated_at=sim.updated_at,
        )
