"""Cache abstraction (DIP) with InMemoryTTLCache implementation."""

from __future__ import annotations

import time
from collections import OrderedDict
from threading import Lock
from typing import Optional, Protocol


class CachePort(Protocol):
    """Port for binary/JSON caching (Redis or in-memory TTL fallback)."""

    def get(self, key: str) -> Optional[bytes]:
        ...

    def set(self, key: str, value: bytes, ttl_seconds: int) -> None:
        ...

    def delete(self, key: str) -> None:
        ...


class InMemoryTTLCache:
    """Thread-safe LRU + TTL in-memory cache implementing CachePort."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max_entries
        self._store: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Optional[bytes]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= now:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: bytes, ttl_seconds: int) -> None:
        expires_at = time.monotonic() + max(1, ttl_seconds)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)
