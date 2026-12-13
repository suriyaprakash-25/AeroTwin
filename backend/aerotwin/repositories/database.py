"""SQLAlchemy ORM schema and session factory."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from sqlalchemy import Boolean, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Base(DeclarativeBase):
    pass


class MeshORM(Base):
    __tablename__ = "meshes"

    mesh_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    source_format: Mapped[str] = mapped_column(String(16), nullable=False)
    vertex_count: Mapped[int] = mapped_column(Integer, nullable=False)
    face_count: Mapped[int] = mapped_column(Integer, nullable=False)
    bounds_json: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_key: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)


class SensorDatasetORM(Base):
    __tablename__ = "sensor_datasets"

    dataset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    noise_std_k: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    true_conductivity_w_mk: Mapped[float] = mapped_column(Float, nullable=True)
    artifact_key: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)


class SimulationORM(Base):
    __tablename__ = "simulations"

    simulation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    mesh_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    pde_type: Mapped[str] = mapped_column(String(64), nullable=False)
    backend: Mapped[str] = mapped_column(String(64), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    discovered_params_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    checkpoint_key: Mapped[str] = mapped_column(String(512), nullable=True)
    frames_key: Mapped[str] = mapped_column(String(512), nullable=True)
    error_message: Mapped[str] = mapped_column(Text, nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=True, unique=True)
    created_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)
    updated_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)


class JobORM(Base):
    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    simulation_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    current_epoch: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_epochs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latest_loss: Mapped[float] = mapped_column(Float, nullable=True)
    history_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    error_message: Mapped[str] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)
    updated_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)


class PhysicsAuditORM(Base):
    __tablename__ = "physics_audits"

    simulation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    audit_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    holdout_collocation_points: Mapped[int] = mapped_column(Integer, nullable=False)
    mean_pde_residual: Mapped[float] = mapped_column(Float, nullable=False)
    max_pde_residual: Mapped[float] = mapped_column(Float, nullable=False)
    boundary_rmse_k: Mapped[float] = mapped_column(Float, nullable=False)
    energy_conservation_drift_pct: Mapped[float] = mapped_column(Float, nullable=False)
    discovered_params_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)


class CFDBenchmarkORM(Base):
    __tablename__ = "cfd_benchmarks"

    simulation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pinn_training_sec: Mapped[float] = mapped_column(Float, nullable=False)
    pinn_inference_ms: Mapped[float] = mapped_column(Float, nullable=False)
    cfd_reference_sec: Mapped[float] = mapped_column(Float, nullable=False)
    speedup_factor: Mapped[float] = mapped_column(Float, nullable=False)
    pinn_vs_cfd_l2_error_pct: Mapped[float] = mapped_column(Float, nullable=False)
    collocation_points: Mapped[int] = mapped_column(Integer, nullable=False)
    device_used: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), default=utc_now_iso)


class DatabaseManager:
    """Manages SQLAlchemy engine and transactional sessions."""

    def __init__(self, database_url: str) -> None:
        if database_url.startswith("sqlite:///"):
            db_path = Path(database_url.replace("sqlite:///", "", 1))
            if str(db_path) != ":memory:":
                db_path.parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self._engine = create_engine(database_url, connect_args=connect_args, future=True)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False, class_=Session)
        Base.metadata.create_all(self._engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        sess = self._session_factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()
