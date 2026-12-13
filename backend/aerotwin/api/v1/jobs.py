"""Async job status polling and WebSocket telemetry endpoints (/api/v1/jobs & /ws/jobs)."""

from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from aerotwin.api.dependencies import AppContainer, get_container
from aerotwin.api.schemas import JobResponse

router = APIRouter(tags=["Jobs"])


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job_status(job_id: str, container: AppContainer = Depends(get_container)) -> JobResponse:
    job = container.simulation_service.get_job(job_id)
    return JobResponse(**asdict(job))


@router.get("/jobs/{job_id}/history")
def get_job_history(job_id: str, container: AppContainer = Depends(get_container)) -> dict[str, object]:
    history = container.simulation_service.get_job_history(job_id)
    return {"job_id": job_id, "history": history}


@router.websocket("/ws/jobs/{job_id}")
async def stream_job_telemetry(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    container: AppContainer = websocket.app.state.container
    topic = f"job.{job_id}"
    queue = container.pubsub.subscribe(topic)
    try:
        job = container.simulation_service.get_job(job_id)
        await websocket.send_json({"event": "snapshot", **asdict(job)})
        if job.status.value in {"COMPLETED", "FAILED", "FAILED_DIVERGED", "CANCELLED"}:
            return
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=1.0)
                await websocket.send_json(event)
                if event.get("event") in {"completed", "failed"}:
                    return
            except asyncio.TimeoutError:
                await websocket.send_json({"event": "heartbeat", "job_id": job_id})
    except WebSocketDisconnect:
        return
    finally:
        container.pubsub.unsubscribe(topic, queue)
