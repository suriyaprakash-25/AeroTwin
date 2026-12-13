"""Centralized configuration management (Singleton pattern)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Optional


@dataclass(frozen=True)
class SolverDefaults:
    """Typed default hyperparameters eliminating magic numbers across SciML modules."""

    hidden_layers: int = 4
    hidden_width: int = 64
    default_epochs: int = 400
    default_batch_size: int = 8192
    min_batch_size: int = 256
    default_learning_rate: float = 1e-3
    lr_backoff_factor: float = 0.5
    divergence_spike_ratio: float = 10.0
    checkpoint_interval_epochs: int = 100
    audit_holdout_points: int = 2000
    audit_residual_threshold: float = 0.05
    default_thermal_diffusivity: float = 0.08
    default_thermal_conductivity: float = 22.0
    default_initial_temp_k: float = 300.0
    default_boundary_temp_k: float = 1150.0
    default_time_window_sec: float = 10.0
    default_playback_fps: int = 20


@dataclass(frozen=True)
class SecuritySettings:
    """Typed security and validation thresholds."""

    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    token_ttl_seconds: int = 3600
    max_upload_bytes: int = 104_857_600  # 100 MiB
    max_mesh_vertices: int = 1_000_000
    rate_limit_per_minute: int = 120
    allowed_mesh_extensions: tuple[str, ...] = (".stl", ".obj", ".ply")
    allowed_cors_origins: tuple[str, ...] = ("http://localhost:8000", "http://127.0.0.1:8000", "http://localhost:5173")


@dataclass(frozen=True)
class AppSettings:
    """Immutable application settings loaded from environment variables."""

    env: str = "development"
    api_prefix: str = "/api/v1"
    database_url: str = "sqlite:///./data/aerotwin.db"
    artifact_dir: Path = Path("./artifacts")
    redis_url: Optional[str] = None
    preferred_device: str = "auto"
    cache_ttl_seconds: int = 3600
    max_collocation_points: int = 10_000_000
    min_collocation_points: int = 64
    solver: SolverDefaults = field(default_factory=SolverDefaults)
    security: SecuritySettings = field(default_factory=SecuritySettings)


class ConfigManager:
    """Thread-safe Singleton providing centralized access to AppSettings."""

    _instance: Optional[ConfigManager] = None
    _lock: Lock = Lock()

    def __init__(self, settings: Optional[AppSettings] = None) -> None:
        self._settings = settings or self._load_from_env()

    @classmethod
    def get_instance(cls) -> ConfigManager:
        """Return the singleton ConfigManager instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_for_testing(cls, settings: Optional[AppSettings] = None) -> ConfigManager:
        """Replace the singleton instance for isolated unit/integration testing."""
        with cls._lock:
            cls._instance = cls(settings=settings)
            return cls._instance

    @property
    def settings(self) -> AppSettings:
        """Return immutable application settings."""
        return self._settings

    @staticmethod
    def _load_from_env() -> AppSettings:
        time_window = float(os.getenv("AEROTWIN_DEFAULT_TIME_WINDOW_SEC", "10.0"))
        fps = int(os.getenv("AEROTWIN_DEFAULT_PLAYBACK_FPS", "20"))
        solver = SolverDefaults(
            default_time_window_sec=time_window,
            default_playback_fps=fps,
        )
        security = SecuritySettings(
            jwt_secret=os.getenv("AEROTWIN_JWT_SECRET", "change-me-in-production"),
            max_upload_bytes=int(os.getenv("AEROTWIN_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024))),
            rate_limit_per_minute=int(os.getenv("AEROTWIN_RATE_LIMIT_PER_MIN", "120")),
        )
        return AppSettings(
            env=os.getenv("AEROTWIN_ENV", "development"),
            api_prefix=os.getenv("AEROTWIN_API_PREFIX", "/api/v1"),
            database_url=os.getenv("AEROTWIN_DATABASE_URL", "sqlite:///./data/aerotwin.db"),
            artifact_dir=Path(os.getenv("AEROTWIN_ARTIFACT_DIR", "./artifacts")),
            redis_url=os.getenv("AEROTWIN_REDIS_URL") or None,
            preferred_device=os.getenv("AEROTWIN_PREFERRED_DEVICE", "auto"),
            solver=solver,
            security=security,
        )
