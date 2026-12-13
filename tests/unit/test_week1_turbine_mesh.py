"""Week 1 Unit Tests: Turbine blade mesh generator, STL/OBJ/PLY parsers, and upload security."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aerotwin.core.config import ConfigManager
from aerotwin.core.exceptions import ValidationError
from aerotwin.core.security import validate_mesh_upload
from aerotwin.meshing.parsers import BladeGeometryGenerator, MeshLoaderFactory
from aerotwin.repositories.artifact_repository import LocalArtifactStore


def test_blade_generator_and_stl_roundtrip(isolated_config: ConfigManager) -> None:
    blade = BladeGeometryGenerator.generate_turbine_blade(span_segments=12, profile_points=20)
    assert blade.vertices.ndim == 2 and blade.vertices.shape[1] == 3
    assert blade.faces.ndim == 2 and blade.faces.shape[1] == 3
    assert np.all(blade.vertices >= -1.0001) and np.all(blade.vertices <= 1.0001)

    stl_bytes = BladeGeometryGenerator.to_ascii_stl(blade)
    parsed = MeshLoaderFactory.create(".stl").parse(stl_bytes)
    assert parsed.source_format == "stl"
    assert len(parsed.faces) == len(blade.faces)


def test_obj_and_ply_parsers(isolated_config: ConfigManager) -> None:
    obj_bytes = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\n"
    obj_mesh = MeshLoaderFactory.create(".obj").parse(obj_bytes)
    assert obj_mesh.source_format == "obj"
    assert obj_mesh.vertices.shape == (4, 3)

    ply_bytes = (
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
        b"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        b"0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
    )
    ply_mesh = MeshLoaderFactory.create(".ply").parse(ply_bytes)
    assert ply_mesh.source_format == "ply"
    assert ply_mesh.faces.shape == (1, 3)


def test_security_rejects_disallowed_extension_and_path_traversal(
    isolated_config: ConfigManager,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError):
        validate_mesh_upload("malware.exe", b"MZ...")

    store = LocalArtifactStore(tmp_path / "artifacts")
    with pytest.raises(ValidationError):
        store.put_bytes("../../escape.txt", b"bad")
