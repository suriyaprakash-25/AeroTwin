"""Asynchronous messaging abstractions: Task Queue (with DLQ) and Pub/Sub for live WebSockets."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable, Optional, Protocol


@dataclass(frozen=True)
class DeadLetterEntry:
    """Failed task captured in the Dead-Letter Queue (DLQ) for diagnostics."""

    job_id: str
    task_name: str
    error_message: str


class PubSubPort(Protocol):
    """Pub/Sub channel abstraction for live training telemetry streaming."""

    def publish(self, topic: str, event: dict[str, Any]) -> None:
        ...

    def subscribe(self, topic: str) -> asyncio.Queue[dict[str, Any]]:
        ...

    def unsubscribe(self, topic: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        ...


class TaskQueuePort(Protocol):
    """Async background task queue port decoupling API threads from compute workers."""

    def enqueue(self, job_id: str, task_name: str, fn: Callable[[], Any]) -> None:
        ...

    def dead_letters(self) -> list[DeadLetterEntry]:
        ...


class InProcessPubSub:
    """Thread-safe Pub/Sub bridging background worker threads and FastAPI async WebSockets."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = defaultdict(list)
        self._lock = Lock()

    def subscribe(self, topic: str) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers[topic].append((loop, queue))
        return queue

    def unsubscribe(self, topic: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers[topic] = [(lp, q) for lp, q in self._subscribers[topic] if q is not queue]

    def publish(self, topic: str, event: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._subscribers.get(topic, []))
        for loop, queue in targets:
            if loop.is_closed():
                continue
            loop.call_soon_threadsafe(self._safe_put, queue, event)

    @staticmethod
    def _safe_put(queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        queue.put_nowait(event)


class ThreadPoolTaskQueue:
    """Async compute task runner with Dead-Letter Queue tracking."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="aerotwin-worker")
        self._dlq: list[DeadLetterEntry] = []
        self._lock = Lock()

    def enqueue(self, job_id: str, task_name: str, fn: Callable[[], Any]) -> None:
        def _runner() -> None:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - worker boundary captures all unhandled errors to DLQ
                with self._lock:
                    self._dlq.append(DeadLetterEntry(job_id=job_id, task_name=task_name, error_message=str(exc)))

        self._executor.submit(_runner)

    def dead_letters(self) -> list[DeadLetterEntry]:
        with self._lock:
            return list(self._dlq)

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
