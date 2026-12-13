"""Shared pytest fixtures isolating DB, artifacts, and singletons per test."""

from __future__ import annotations

from pathlib import Path

import pytest

from aerotwin.core.config import AppSettings, ConfigManager
from aerotwin.core.device import ComputeDeviceRegistry


@pytest.fixture()
def isolated_config(tmp_path: Path) -> ConfigManager:
    db_path = tmp_path / "test_aerotwin.db"
    artifact_dir = tmp_path / "artifacts"
    settings = AppSettings(
        env="development",
        database_url=f"sqlite:///{db_path}",
        artifact_dir=artifact_dir,
        preferred_device="cpu",
    )
    ComputeDeviceRegistry.reset_for_testing("cpu")
    return ConfigManager.reset_for_testing(settings)
