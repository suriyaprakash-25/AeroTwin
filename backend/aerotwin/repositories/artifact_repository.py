"""Local filesystem artifact store implementing ArtifactStorePort (S3-swappable via DIP)."""

from __future__ import annotations

from pathlib import Path

from aerotwin.core.exceptions import ResourceNotFoundError, ValidationError


class LocalArtifactStore:
    """Stores binary meshes, PyTorch checkpoints, and Float32 frame arrays safely under root_dir."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def resolve_safe_path(self, key: str) -> Path:
        clean_key = key.lstrip("/")
        target = (self._root / clean_key).resolve()
        if not str(target).startswith(str(self._root)):
            raise ValidationError("Invalid artifact key: path traversal blocked.")
        return target

    def put_bytes(self, key: str, data: bytes) -> str:
        target = self.resolve_safe_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return key

    def get_bytes(self, key: str) -> bytes:
        target = self.resolve_safe_path(key)
        if not target.exists():
            raise ResourceNotFoundError(f"Artifact '{key}' not found.")
        return target.read_bytes()

    def delete(self, key: str) -> None:
        target = self.resolve_safe_path(key)
        if target.exists():
            target.unlink()

    def exists(self, key: str) -> bool:
        return self.resolve_safe_path(key).exists()
