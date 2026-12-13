"""Simulation, Job, PhysicsAudit, and CFDBenchmark Repositories (DAO layer)."""

from __future__ import annotations

import json
from typing import Optional

from sqlalchemy import select

from aerotwin.core.exceptions import ResourceNotFoundError
from aerotwin.domain.enums import JobStatus, PDEType, SimulationMode, SolverBackend
from aerotwin.domain.models import AuditReport, BenchmarkComparison, JobRecord, SimulationRecord
from aerotwin.repositories.database import (
    CFDBenchmarkORM,
    DatabaseManager,
    JobORM,
    PhysicsAuditORM,
    SimulationORM,
    utc_now_iso,
)


class SimulationRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create(self, rec: SimulationRecord, idempotency_key: Optional[str] = None) -> SimulationRecord:
        with self._db.session() as sess:
            orm = SimulationORM(
                simulation_id=rec.simulation_id,
                name=rec.name,
                mesh_id=rec.mesh_id,
                mode=rec.mode.value,
                status=rec.status.value,
                pde_type=rec.pde_type.value,
                backend=rec.backend.value,
                config_json=json.dumps(rec.config_json),
                discovered_params_json=json.dumps(rec.discovered_params),
                checkpoint_key=rec.checkpoint_key,
                frames_key=rec.frames_key,
                error_message=rec.error_message,
                idempotency_key=idempotency_key,
                created_at=rec.created_at,
                updated_at=rec.updated_at,
            )
            sess.add(orm)
        return rec

    def get_by_idempotency_key(self, key: str) -> Optional[SimulationRecord]:
        with self._db.session() as sess:
            orm = sess.scalar(select(SimulationORM).where(SimulationORM.idempotency_key == key))
            return self._to_domain(orm) if orm else None

    def get(self, simulation_id: str) -> SimulationRecord:
        with self._db.session() as sess:
            orm = sess.get(SimulationORM, simulation_id)
            if orm is None:
                raise ResourceNotFoundError(f"Simulation '{simulation_id}' not found.")
            return self._to_domain(orm)

    def list_simulations(
        self,
        limit: int = 20,
        offset: int = 0,
        mode: Optional[SimulationMode] = None,
    ) -> list[SimulationRecord]:
        with self._db.session() as sess:
            stmt = select(SimulationORM).order_by(SimulationORM.created_at.desc())
            if mode is not None:
                stmt = stmt.where(SimulationORM.mode == mode.value)
            rows = sess.scalars(stmt.offset(offset).limit(limit)).all()
            return [self._to_domain(r) for r in rows]

    def update_state(
        self,
        simulation_id: str,
        status: JobStatus,
        discovered_params: Optional[dict[str, float]] = None,
        checkpoint_key: Optional[str] = None,
        frames_key: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._db.session() as sess:
            orm = sess.get(SimulationORM, simulation_id)
            if orm is None:
                raise ResourceNotFoundError(f"Simulation '{simulation_id}' not found.")
            orm.status = status.value
            orm.updated_at = utc_now_iso()
            if discovered_params is not None:
                orm.discovered_params_json = json.dumps(discovered_params)
            if checkpoint_key is not None:
                orm.checkpoint_key = checkpoint_key
            if frames_key is not None:
                orm.frames_key = frames_key
            if error_message is not None:
                orm.error_message = error_message

    def delete(self, simulation_id: str) -> SimulationRecord:
        with self._db.session() as sess:
            orm = sess.get(SimulationORM, simulation_id)
            if orm is None:
                raise ResourceNotFoundError(f"Simulation '{simulation_id}' not found.")
            rec = self._to_domain(orm)
            sess.delete(orm)
            return rec

    @staticmethod
    def _to_domain(orm: SimulationORM) -> SimulationRecord:
        return SimulationRecord(
            simulation_id=orm.simulation_id,
            name=orm.name,
            mesh_id=orm.mesh_id,
            mode=SimulationMode(orm.mode),
            status=JobStatus(orm.status),
            pde_type=PDEType(orm.pde_type),
            backend=SolverBackend(orm.backend),
            config_json=json.loads(orm.config_json),
            created_at=orm.created_at,
            updated_at=orm.updated_at,
            discovered_params=json.loads(orm.discovered_params_json),
            checkpoint_key=orm.checkpoint_key,
            frames_key=orm.frames_key,
            error_message=orm.error_message,
        )


class JobRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create(self, rec: JobRecord) -> JobRecord:
        with self._db.session() as sess:
            sess.add(
                JobORM(
                    job_id=rec.job_id,
                    simulation_id=rec.simulation_id,
                    status=rec.status.value,
                    current_epoch=rec.current_epoch,
                    total_epochs=rec.total_epochs,
                    latest_loss=rec.latest_loss,
                    history_json="[]",
                    error_message=rec.error_message,
                    created_at=rec.created_at,
                    updated_at=rec.updated_at,
                )
            )
        return rec

    def get(self, job_id: str) -> JobRecord:
        with self._db.session() as sess:
            orm = sess.get(JobORM, job_id)
            if orm is None:
                raise ResourceNotFoundError(f"Job '{job_id}' not found.")
            return JobRecord(
                job_id=orm.job_id,
                simulation_id=orm.simulation_id,
                status=JobStatus(orm.status),
                current_epoch=orm.current_epoch,
                total_epochs=orm.total_epochs,
                latest_loss=orm.latest_loss,
                created_at=orm.created_at,
                updated_at=orm.updated_at,
                error_message=orm.error_message,
            )

    def get_history(self, job_id: str) -> list[dict[str, object]]:
        with self._db.session() as sess:
            orm = sess.get(JobORM, job_id)
            if orm is None:
                raise ResourceNotFoundError(f"Job '{job_id}' not found.")
            return json.loads(orm.history_json)

    def get_history_by_simulation(self, simulation_id: str) -> list[dict[str, object]]:
        with self._db.session() as sess:
            orm = sess.scalar(select(JobORM).where(JobORM.simulation_id == simulation_id).order_by(JobORM.created_at.desc()))
            if orm is None:
                return []
            return json.loads(orm.history_json)

    def update_progress(
        self,
        job_id: str,
        status: JobStatus,
        current_epoch: Optional[int] = None,
        latest_loss: Optional[float] = None,
        history: Optional[list[dict[str, object]]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._db.session() as sess:
            orm = sess.get(JobORM, job_id)
            if orm is None:
                return
            orm.status = status.value
            orm.updated_at = utc_now_iso()
            if current_epoch is not None:
                orm.current_epoch = current_epoch
            if latest_loss is not None:
                orm.latest_loss = latest_loss
            if history is not None:
                orm.history_json = json.dumps(history)
            if error_message is not None:
                orm.error_message = error_message


class AuditRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def save(self, report: AuditReport) -> None:
        with self._db.session() as sess:
            existing = sess.get(PhysicsAuditORM, report.simulation_id)
            if existing:
                sess.delete(existing)
                sess.flush()
            sess.add(
                PhysicsAuditORM(
                    simulation_id=report.simulation_id,
                    audit_passed=report.audit_passed,
                    holdout_collocation_points=report.holdout_collocation_points,
                    mean_pde_residual=report.mean_pde_residual,
                    max_pde_residual=report.max_pde_residual,
                    boundary_rmse_k=report.boundary_rmse_k,
                    energy_conservation_drift_pct=report.energy_conservation_drift_pct,
                    discovered_params_json=json.dumps(report.discovered_parameters),
                )
            )

    def get(self, simulation_id: str) -> AuditReport:
        with self._db.session() as sess:
            orm = sess.get(PhysicsAuditORM, simulation_id)
            if orm is None:
                raise ResourceNotFoundError(f"Physics audit for simulation '{simulation_id}' not found.")
            return AuditReport(
                simulation_id=orm.simulation_id,
                audit_passed=orm.audit_passed,
                holdout_collocation_points=orm.holdout_collocation_points,
                mean_pde_residual=orm.mean_pde_residual,
                max_pde_residual=orm.max_pde_residual,
                boundary_rmse_k=orm.boundary_rmse_k,
                energy_conservation_drift_pct=orm.energy_conservation_drift_pct,
                discovered_parameters=json.loads(orm.discovered_params_json),
            )


class BenchmarkRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def save(self, bench: BenchmarkComparison) -> None:
        with self._db.session() as sess:
            existing = sess.get(CFDBenchmarkORM, bench.simulation_id)
            if existing:
                sess.delete(existing)
                sess.flush()
            sess.add(
                CFDBenchmarkORM(
                    simulation_id=bench.simulation_id,
                    pinn_training_sec=bench.pinn_training_sec,
                    pinn_inference_ms=bench.pinn_inference_ms,
                    cfd_reference_sec=bench.cfd_reference_sec,
                    speedup_factor=bench.speedup_factor,
                    pinn_vs_cfd_l2_error_pct=bench.pinn_vs_cfd_l2_error_pct,
                    collocation_points=bench.collocation_points,
                    device_used=bench.device_used,
                )
            )

    def get(self, simulation_id: str) -> BenchmarkComparison:
        with self._db.session() as sess:
            orm = sess.get(CFDBenchmarkORM, simulation_id)
            if orm is None:
                raise ResourceNotFoundError(f"Benchmark for simulation '{simulation_id}' not found.")
            return BenchmarkComparison(
                simulation_id=orm.simulation_id,
                pinn_training_sec=orm.pinn_training_sec,
                pinn_inference_ms=orm.pinn_inference_ms,
                cfd_reference_sec=orm.cfd_reference_sec,
                speedup_factor=orm.speedup_factor,
                pinn_vs_cfd_l2_error_pct=orm.pinn_vs_cfd_l2_error_pct,
                collocation_points=orm.collocation_points,
                device_used=orm.device_used,
            )
