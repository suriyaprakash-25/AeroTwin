"""Mesh ingestion, normalization, caching, and default turbine blade provisioning."""

from __future__ import annotations

import json
import uuid

from aerotwin.core.cache import CachePort
from aerotwin.core.config import ConfigManager
from aerotwin.core.security import validate_mesh_upload
from aerotwin.domain.interfaces import ArtifactStorePort
from aerotwin.domain.models import ParsedMesh
from aerotwin.meshing.parsers import (
    BladeGeometryGenerator,
    MeshLoaderFactory,
    deserialize_mesh_npz,
    serialize_mesh_npz,
)
from aerotwin.repositories.database import utc_now_iso
from aerotwin.repositories.mesh_repository import MeshMetadata, MeshRepository


class MeshService:
    """Business logic for 3D turbine blade CAD mesh ingestion and geometry retrieval."""

    def __init__(
        self,
        mesh_repo: MeshRepository,
        artifact_store: ArtifactStorePort,
        cache: CachePort,
    ) -> None:
        self._repo = mesh_repo
        self._store = artifact_store
        self._cache = cache

    def upload_mesh(self, name: str, filename: str, raw_bytes: bytes) -> MeshMetadata:
        ext = validate_mesh_upload(filename, raw_bytes)
        parser = MeshLoaderFactory.create(ext)
        parsed = parser.parse(raw_bytes)
        return self._persist_parsed_mesh(name=name, parsed=parsed)

    def ensure_default_turbine_blade(self) -> MeshMetadata:
        existing = self._repo.list_all(limit=1, offset=0)
        if existing:
            return existing[0]
        parsed = BladeGeometryGenerator.generate_turbine_blade()
        return self._persist_parsed_mesh(name="NACA-Twisted-Turbine-Blade-Default", parsed=parsed)

    def get_mesh(self, mesh_id: str) -> MeshMetadata:
        return self._repo.get(mesh_id)

    def list_meshes(self, limit: int = 50, offset: int = 0) -> list[MeshMetadata]:
        return self._repo.list_all(limit=limit, offset=offset)

    def load_parsed_mesh(self, mesh_id: str) -> ParsedMesh:
        meta = self._repo.get(mesh_id)
        raw_npz = self._store.get_bytes(meta.artifact_key)
        return deserialize_mesh_npz(raw_npz, source_format=meta.source_format)

    def get_geometry_payload(self, mesh_id: str) -> dict[str, object]:
        cache_key = f"mesh:{mesh_id}:geometry"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return json.loads(cached.decode("utf-8"))

        meta = self._repo.get(mesh_id)
        parsed = deserialize_mesh_npz(self._store.get_bytes(meta.artifact_key), meta.source_format)
        payload: dict[str, object] = {
            "mesh_id": meta.mesh_id,
            "name": meta.name,
            "vertex_count": int(parsed.vertices.shape[0]),
            "face_count": int(parsed.faces.shape[0]),
            "bounds": meta.bounds,
            "vertices": parsed.vertices.flatten().tolist(),
            "indices": parsed.faces.flatten().tolist(),
            "normals": parsed.normals.flatten().tolist(),
        }
        ttl = ConfigManager.get_instance().settings.cache_ttl_seconds
        self._cache.set(cache_key, json.dumps(payload).encode("utf-8"), ttl_seconds=ttl)
        return payload

    def _persist_parsed_mesh(self, name: str, parsed: ParsedMesh) -> MeshMetadata:
        mesh_id = f"mesh_{uuid.uuid4().hex[:10]}"
        artifact_key = f"meshes/{mesh_id}/mesh.npz"
        self._store.put_bytes(artifact_key, serialize_mesh_npz(parsed))
        meta = MeshMetadata(
            mesh_id=mesh_id,
            name=name,
            source_format=parsed.source_format,
            vertex_count=int(parsed.vertices.shape[0]),
            face_count=int(parsed.faces.shape[0]),
            bounds={
                "min_corner": list(parsed.bounds.min_corner),
                "max_corner": list(parsed.bounds.max_corner),
            },
            artifact_key=artifact_key,
            created_at=utc_now_iso(),
        )
        return self._repo.create(meta)
