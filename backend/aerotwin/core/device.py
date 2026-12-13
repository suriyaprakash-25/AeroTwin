"""Compute device registry and OOM-safe adaptive batching (Singleton pattern)."""

from __future__ import annotations

from threading import Lock
from typing import Callable, Optional, TypeVar

import torch

from aerotwin.core.config import ConfigManager

T = TypeVar("T")


class ComputeDeviceRegistry:
    """Thread-safe Singleton managing CUDA / Apple MPS / CPU device selection and OOM fallback."""

    _instance: Optional[ComputeDeviceRegistry] = None
    _lock: Lock = Lock()

    def __init__(self, preferred: Optional[str] = None) -> None:
        pref = (preferred or ConfigManager.get_instance().settings.preferred_device).lower()
        self._device = self._resolve_device(pref)

    @classmethod
    def get_instance(cls) -> ComputeDeviceRegistry:
        """Return the singleton ComputeDeviceRegistry instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_for_testing(cls, preferred: str = "cpu") -> ComputeDeviceRegistry:
        """Reset singleton for deterministic test environments."""
        with cls._lock:
            cls._instance = cls(preferred=preferred)
            return cls._instance

    @staticmethod
    def _resolve_device(preferred: str) -> torch.device:
        if preferred == "cpu":
            return torch.device("cpu")
        if preferred == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if preferred == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        if preferred == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return torch.device("mps")
        return torch.device("cpu")

    @property
    def device(self) -> torch.device:
        """Return active PyTorch compute device."""
        return self._device

    def device_summary(self) -> dict[str, object]:
        """Return hardware acceleration metadata for health and benchmark endpoints."""
        return {
            "active_device": str(self._device),
            "cuda_available": torch.cuda.is_available(),
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        }

    def execute_with_oom_backoff(
        self,
        initial_batch_size: int,
        min_batch_size: int,
        fn: Callable[[int], T],
    ) -> T:
        """Run a GPU/accelerator operation, halving batch size on OOM until min_batch_size."""
        batch_size = max(initial_batch_size, min_batch_size)
        while True:
            try:
                return fn(batch_size)
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower()
                if not is_oom or batch_size <= min_batch_size:
                    raise
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()
                batch_size = max(min_batch_size, batch_size // 2)
