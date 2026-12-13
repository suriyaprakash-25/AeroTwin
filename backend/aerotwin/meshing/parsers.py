"""CAD mesh parsers (STL, OBJ, PLY), Factory, and parametric turbine blade generator."""

from __future__ import annotations

import struct
from typing import Iterable

import numpy as np

from aerotwin.core.config import ConfigManager
from aerotwin.core.exceptions import ValidationError
from aerotwin.domain.interfaces import MeshParser
from aerotwin.domain.models import MeshBounds, ParsedMesh

_EPSILON = 1e-8
_STL_HEADER_BYTES = 80
_STL_TRIANGLE_RECORD_BYTES = 50


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals for a triangle mesh."""
    normals = np.zeros_like(vertices, dtype=np.float32)
    if len(faces) == 0:
        return normals
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > _EPSILON, normals / np.maximum(norms, _EPSILON), np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
    return normals.astype(np.float32)


def normalize_mesh_geometry(vertices: np.ndarray, faces: np.ndarray, source_format: str) -> ParsedMesh:
    """Center and uniformly scale vertices into [-1, 1]^3 and enforce safety limits."""
    max_verts = ConfigManager.get_instance().settings.security.max_mesh_vertices
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValidationError("Mesh must contain at least 3 3D vertices.")
    if len(vertices) > max_verts:
        raise ValidationError(f"Mesh vertex count ({len(vertices)}) exceeds limit ({max_verts}).")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 1:
        raise ValidationError("Mesh must contain at least 1 triangle face.")

    verts = vertices.astype(np.float32)
    min_c = verts.min(axis=0)
    max_c = verts.max(axis=0)
    center = 0.5 * (min_c + max_c)
    half_extent = float(np.max(max_c - min_c)) * 0.5
    scale = half_extent if half_extent > _EPSILON else 1.0
    norm_verts = ((verts - center) / scale).astype(np.float32)
    faces_i32 = faces.astype(np.int32)
    normals = compute_vertex_normals(norm_verts, faces_i32)
    n_min = tuple(float(v) for v in norm_verts.min(axis=0))
    n_max = tuple(float(v) for v in norm_verts.max(axis=0))
    return ParsedMesh(
        vertices=norm_verts,
        faces=faces_i32,
        normals=normals,
        bounds=MeshBounds(min_corner=(n_min[0], n_min[1], n_min[2]), max_corner=(n_max[0], n_max[1], n_max[2])),
        source_format=source_format,
    )


def _deduplicate_triangle_soup(tri_vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate raw triangle vertices (N_tri*3, 3) into indexed (vertices, faces)."""
    rounded = np.round(tri_vertices, decimals=6)
    _, unique_idx, inverse_idx = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    vertices = tri_vertices[unique_idx].astype(np.float32)
    faces = inverse_idx.reshape(-1, 3).astype(np.int32)
    return vertices, faces


class STLMeshParser:
    """Parser for both ASCII and Binary STL CAD files."""

    def parse(self, raw_bytes: bytes) -> ParsedMesh:
        if self._looks_like_binary_stl(raw_bytes):
            tri_verts = self._parse_binary(raw_bytes)
        else:
            tri_verts = self._parse_ascii(raw_bytes)
        vertices, faces = _deduplicate_triangle_soup(tri_verts)
        return normalize_mesh_geometry(vertices, faces, source_format="stl")

    @staticmethod
    def _looks_like_binary_stl(raw_bytes: bytes) -> bool:
        if len(raw_bytes) < _STL_HEADER_BYTES + 4:
            return False
        tri_count = struct.unpack_from("<I", raw_bytes, _STL_HEADER_BYTES)[0]
        expected_len = _STL_HEADER_BYTES + 4 + tri_count * _STL_TRIANGLE_RECORD_BYTES
        if len(raw_bytes) == expected_len:
            return True
        head = raw_bytes[:256].lstrip()
        return not head.startswith(b"solid")

    @staticmethod
    def _parse_binary(raw_bytes: bytes) -> np.ndarray:
        tri_count = struct.unpack_from("<I", raw_bytes, _STL_HEADER_BYTES)[0]
        expected_len = _STL_HEADER_BYTES + 4 + tri_count * _STL_TRIANGLE_RECORD_BYTES
        if tri_count == 0 or len(raw_bytes) < expected_len:
            raise ValidationError("Corrupted or empty binary STL payload.")
        tri_verts = np.empty((tri_count * 3, 3), dtype=np.float32)
        offset = _STL_HEADER_BYTES + 4
        for idx in range(tri_count):
            floats = struct.unpack_from("<12f", raw_bytes, offset)
            tri_verts[idx * 3 + 0] = floats[3:6]
            tri_verts[idx * 3 + 1] = floats[6:9]
            tri_verts[idx * 3 + 2] = floats[9:12]
            offset += _STL_TRIANGLE_RECORD_BYTES
        return tri_verts

    @staticmethod
    def _parse_ascii(raw_bytes: bytes) -> np.ndarray:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError("Invalid ASCII STL encoding.") from exc
        pts: list[list[float]] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("vertex "):
                parts = stripped.split()
                if len(parts) != 4:
                    raise ValidationError(f"Malformed STL vertex line: '{stripped}'.")
                pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if len(pts) < 3 or len(pts) % 3 != 0:
            raise ValidationError("ASCII STL does not contain valid triangle facets.")
        return np.asarray(pts, dtype=np.float32)


class OBJMeshParser:
    """Parser for Wavefront OBJ files with fan triangulation for polygons."""

    def parse(self, raw_bytes: bytes) -> ParsedMesh:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError("Invalid OBJ UTF-8 encoding.") from exc

        verts: list[list[float]] = []
        faces: list[list[int]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                indices = [self._resolve_vertex_index(tok, len(verts)) for tok in parts[1:]]
                for k in range(1, len(indices) - 1):
                    faces.append([indices[0], indices[k], indices[k + 1]])

        if not verts or not faces:
            raise ValidationError("OBJ payload contains no valid vertices or faces.")
        return normalize_mesh_geometry(np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32), "obj")

    @staticmethod
    def _resolve_vertex_index(token: str, total_verts: int) -> int:
        raw_idx = int(token.split("/")[0])
        idx = raw_idx - 1 if raw_idx > 0 else total_verts + raw_idx
        if idx < 0 or idx >= total_verts:
            raise ValidationError(f"OBJ face vertex index out of bounds: '{token}'.")
        return idx


class PLYMeshParser:
    """Parser for ASCII PLY triangle/polygon meshes."""

    def parse(self, raw_bytes: bytes) -> ParsedMesh:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError("Only ASCII UTF-8 PLY meshes are currently supported.") from exc
        lines = text.splitlines()
        if not lines or lines[0].strip() != "ply":
            raise ValidationError("Invalid PLY header.")

        vertex_count = 0
        face_count = 0
        header_end = -1
        for i, raw_line in enumerate(lines):
            line = raw_line.strip()
            if line.startswith("format ") and "ascii" not in line:
                raise ValidationError("Only ASCII PLY format is supported.")
            if line.startswith("element vertex "):
                vertex_count = int(line.split()[2])
            elif line.startswith("element face "):
                face_count = int(line.split()[2])
            elif line == "end_header":
                header_end = i + 1
                break

        if header_end < 0 or vertex_count < 3 or face_count < 1:
            raise ValidationError("Incomplete PLY mesh header or zero elements.")

        verts = np.asarray(
            [[float(v) for v in lines[header_end + j].split()[:3]] for j in range(vertex_count)],
            dtype=np.float32,
        )
        faces: list[list[int]] = []
        face_start = header_end + vertex_count
        for j in range(face_count):
            tokens = [int(t) for t in lines[face_start + j].split()]
            n = tokens[0]
            poly = tokens[1 : 1 + n]
            for k in range(1, len(poly) - 1):
                faces.append([poly[0], poly[k], poly[k + 1]])
        return normalize_mesh_geometry(verts, np.asarray(faces, dtype=np.int32), "ply")


class MeshLoaderFactory:
    """Factory mapping CAD file extensions to concrete MeshParser strategies."""

    _REGISTRY: dict[str, type[MeshParser]] = {
        ".stl": STLMeshParser,
        ".obj": OBJMeshParser,
        ".ply": PLYMeshParser,
    }

    @classmethod
    def create(cls, extension: str) -> MeshParser:
        ext = extension.lower()
        parser_cls = cls._REGISTRY.get(ext)
        if parser_cls is None:
            raise ValidationError(f"No mesh parser registered for extension '{ext}'.")
        return parser_cls()


class BladeGeometryGenerator:
    """Generates a parametric 3D twisted NACA-profile turbine blade mesh."""

    @staticmethod
    def generate_turbine_blade(span_segments: int = 24, profile_points: int = 36) -> ParsedMesh:
        """Build a closed, twisted, tapered 3D turbine blade triangle mesh."""
        if span_segments < 4 or profile_points < 12:
            raise ValidationError("Turbine blade generator requires span_segments >= 4 and profile_points >= 12.")

        theta = np.linspace(0.0, 2.0 * np.pi, profile_points, endpoint=False)
        # Cosine spacing around airfoil perimeter (0 -> chord -> 0)
        xc = 0.5 * (1.0 - np.cos(theta))
        # NACA 4-digit symmetric thickness + mild camber for realistic turbine airfoil cross-section
        thickness = 0.16 * (
            0.2969 * np.sqrt(np.clip(xc, 0.0, 1.0))
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - 0.1015 * xc**4
        )
        camber = 0.06 * np.sin(np.pi * xc)
        sign = np.where(theta <= np.pi, 1.0, -1.0)
        local_x = xc - 0.5
        local_y = camber + sign * thickness

        vertices_list: list[np.ndarray] = []
        span_positions = np.linspace(-1.0, 1.0, span_segments)
        for s_norm in span_positions:
            taper = 1.0 - 0.38 * ((s_norm + 1.0) * 0.5)
            twist_rad = 0.55 * ((s_norm + 1.0) * 0.5)
            cos_t, sin_t = np.cos(twist_rad), np.sin(twist_rad)
            x_rot = taper * (local_x * cos_t - local_y * sin_t)
            y_rot = taper * (local_x * sin_t + local_y * cos_t)
            z_span = np.full_like(x_rot, s_norm * 1.15)
            ring = np.stack([x_rot, y_rot, z_span], axis=1)
            vertices_list.append(ring)

        ring_verts = np.vstack(vertices_list).astype(np.float32)
        root_center = np.array([[0.0, 0.0, -1.15]], dtype=np.float32)
        tip_center = np.array([[0.0, 0.0, 1.15]], dtype=np.float32)
        vertices = np.vstack([ring_verts, root_center, tip_center])
        root_idx = len(ring_verts)
        tip_idx = len(ring_verts) + 1

        faces: list[list[int]] = []
        for s in range(span_segments - 1):
            base0 = s * profile_points
            base1 = (s + 1) * profile_points
            for p in range(profile_points):
                p_next = (p + 1) % profile_points
                a, b = base0 + p, base0 + p_next
                c, d = base1 + p, base1 + p_next
                faces.append([a, b, d])
                faces.append([a, d, c])

        # Cap root and tip sections
        tip_base = (span_segments - 1) * profile_points
        for p in range(profile_points):
            p_next = (p + 1) % profile_points
            faces.append([root_idx, p_next, p])
            faces.append([tip_idx, tip_base + p, tip_base + p_next])

        return normalize_mesh_geometry(vertices, np.asarray(faces, dtype=np.int32), source_format="stl")

    @staticmethod
    def to_ascii_stl(mesh: ParsedMesh, solid_name: str = "aerotwin_blade") -> bytes:
        """Serialize a ParsedMesh into ASCII STL bytes for download or storage."""
        lines: list[str] = [f"solid {solid_name}"]
        v0 = mesh.vertices[mesh.faces[:, 0]]
        v1 = mesh.vertices[mesh.faces[:, 1]]
        v2 = mesh.vertices[mesh.faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(norms > _EPSILON, fn / np.maximum(norms, _EPSILON), np.array([[0.0, 0.0, 1.0]]))
        for i in range(len(mesh.faces)):
            n = fn[i]
            p0, p1, p2 = v0[i], v1[i], v2[i]
            lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
            lines.append("    outer loop")
            lines.append(f"      vertex {p0[0]:.6f} {p0[1]:.6f} {p0[2]:.6f}")
            lines.append(f"      vertex {p1[0]:.6f} {p1[1]:.6f} {p1[2]:.6f}")
            lines.append(f"      vertex {p2[0]:.6f} {p2[1]:.6f} {p2[2]:.6f}")
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {solid_name}")
        return "\n".join(lines).encode("utf-8")


def serialize_mesh_npz(mesh: ParsedMesh) -> bytes:
    """Serialize ParsedMesh arrays into compressed NPZ bytes."""
    import io

    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        vertices=mesh.vertices,
        faces=mesh.faces,
        normals=mesh.normals,
        min_corner=np.asarray(mesh.bounds.min_corner, dtype=np.float32),
        max_corner=np.asarray(mesh.bounds.max_corner, dtype=np.float32),
    )
    return buf.getvalue()


def deserialize_mesh_npz(raw_bytes: bytes, source_format: str) -> ParsedMesh:
    """Load ParsedMesh from compressed NPZ bytes."""
    import io

    with np.load(io.BytesIO(raw_bytes)) as data:
        min_c = tuple(float(v) for v in data["min_corner"])
        max_c = tuple(float(v) for v in data["max_corner"])
        return ParsedMesh(
            vertices=data["vertices"].astype(np.float32),
            faces=data["faces"].astype(np.int32),
            normals=data["normals"].astype(np.float32),
            bounds=MeshBounds(min_corner=(min_c[0], min_c[1], min_c[2]), max_corner=(max_c[0], max_c[1], max_c[2])),
            source_format=source_format,
        )
