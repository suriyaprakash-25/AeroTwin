"""Mesh and SensorDataset Repositories (DAO layer)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import select

from aerotwin.core.exceptions import ResourceNotFoundError
from aerotwin.repositories.database import DatabaseManager, MeshORM, SensorDatasetORM, utc_now_iso


@dataclass(frozen=True)
class MeshMetadata:
    mesh_id: str
    name: str
    source_format: str
    vertex_count: int
    face_count: int
    bounds: dict[str, list[float]]
    artifact_key: str
    created_at: str


@dataclass(frozen=True)
class SensorDatasetMetadata:
    dataset_id: str
    name: str
    sample_count: int
    noise_std_k: float
    true_conductivity_w_mk: Optional[float]
    artifact_key: str
    created_at: str


class MeshRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create(self, meta: MeshMetadata) -> MeshMetadata:
        with self._db.session() as sess:
            orm = MeshORM(
                mesh_id=meta.mesh_id,
                name=meta.name,
                source_format=meta.source_format,
                vertex_count=meta.vertex_count,
                face_count=meta.face_count,
                bounds_json=json.dumps(meta.bounds),
                artifact_key=meta.artifact_key,
                created_at=meta.created_at or utc_now_iso(),
            )
            sess.add(orm)
        return meta

    def get(self, mesh_id: str) -> MeshMetadata:
        with self._db.session() as sess:
            orm = sess.get(MeshORM, mesh_id)
            if orm is None:
                raise ResourceNotFoundError(f"Mesh '{mesh_id}' not found.")
            return self._to_dto(orm)

    def list_all(self, limit: int = 50, offset: int = 0) -> list[MeshMetadata]:
        with self._db.session() as sess:
            rows = sess.scalars(select(MeshORM).order_by(MeshORM.created_at.desc()).offset(offset).limit(limit)).all()
            return [self._to_dto(r) for r in rows]

    @staticmethod
    def _to_dto(orm: MeshORM) -> MeshMetadata:
        return MeshMetadata(
            mesh_id=orm.mesh_id,
            name=orm.name,
            source_format=orm.source_format,
            vertex_count=orm.vertex_count,
            face_count=orm.face_count,
            bounds=json.loads(orm.bounds_json),
            artifact_key=orm.artifact_key,
            created_at=orm.created_at,
        )


class SensorDatasetRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create(self, meta: SensorDatasetMetadata) -> SensorDatasetMetadata:
        with self._db.session() as sess:
            orm = SensorDatasetORM(
                dataset_id=meta.dataset_id,
                name=meta.name,
                sample_count=meta.sample_count,
                noise_std_k=meta.noise_std_k,
                true_conductivity_w_mk=meta.true_conductivity_w_mk,
                artifact_key=meta.artifact_key,
                created_at=meta.created_at or utc_now_iso(),
            )
            sess.add(orm)
        return meta

    def get(self, dataset_id: str) -> SensorDatasetMetadata:
        with self._db.session() as sess:
            orm = sess.get(SensorDatasetORM, dataset_id)
            if orm is None:
                raise ResourceNotFoundError(f"Sensor dataset '{dataset_id}' not found.")
            return SensorDatasetMetadata(
                dataset_id=orm.dataset_id,
                name=orm.name,
                sample_count=orm.sample_count,
                noise_std_k=orm.noise_std_k,
                true_conductivity_w_mk=orm.true_conductivity_w_mk,
                artifact_key=orm.artifact_key,
                created_at=orm.created_at,
            )
