"""Observer pattern implementations for PINN training telemetry, checkpointing, and stability."""

from __future__ import annotations

import io
import math
from dataclasses import asdict

import torch

from aerotwin.core.config import ConfigManager
from aerotwin.core.exceptions import PhysicsDivergenceError
from aerotwin.core.messaging import PubSubPort
from aerotwin.domain.enums import JobStatus
from aerotwin.domain.interfaces import ArtifactStorePort
from aerotwin.domain.models import TrainingEpochMetrics, TrainingResult
from aerotwin.repositories.simulation_repository import JobRepository


class WebSocketTelemetryObserver:
    """Streams epoch metrics over Pub/Sub and persists progress to JobRepository."""

    def __init__(
        self,
        job_id: str,
        simulation_id: str,
        pubsub: PubSubPort,
        job_repo: JobRepository,
        emit_interval: int = 10,
    ) -> None:
        self._job_id = job_id
        self._simulation_id = simulation_id
        self._pubsub = pubsub
        self._job_repo = job_repo
        self._emit_interval = max(1, emit_interval)
        self._history: list[dict[str, object]] = []

    @property
    def history(self) -> list[dict[str, object]]:
        return self._history

    def on_epoch_end(
        self,
        metrics: TrainingEpochMetrics,
        model: torch.nn.Module,
        params: dict[str, torch.Tensor],
    ) -> None:
        is_periodic = metrics.epoch % self._emit_interval == 0
        is_edge = metrics.epoch == 1 or metrics.epoch == metrics.total_epochs
        if not (is_periodic or is_edge):
            return

        payload = asdict(metrics)
        self._history.append(payload)
        self._job_repo.update_progress(
            job_id=self._job_id,
            status=JobStatus.RUNNING,
            current_epoch=metrics.epoch,
            latest_loss=metrics.loss_total,
            history=self._history,
        )
        self._pubsub.publish(
            f"job.{self._job_id}",
            {
                "event": "epoch_metrics",
                "job_id": self._job_id,
                "simulation_id": self._simulation_id,
                **payload,
            },
        )

    def on_run_complete(self, result: TrainingResult) -> None:
        self._pubsub.publish(
            f"job.{self._job_id}",
            {
                "event": "completed",
                "job_id": self._job_id,
                "simulation_id": self._simulation_id,
                "final_loss": result.final_loss,
                "elapsed_sec": result.elapsed_sec,
                "discovered_parameters": result.discovered_parameters,
            },
        )


class CheckpointObserver:
    """Periodically persists PyTorch model and physical parameter checkpoints."""

    def __init__(
        self,
        simulation_id: str,
        artifact_store: ArtifactStorePort,
        interval_epochs: int = 100,
    ) -> None:
        self._simulation_id = simulation_id
        self._store = artifact_store
        self._interval = max(1, interval_epochs)
        self.latest_checkpoint_key: str | None = None

    def save_now(
        self,
        epoch: int,
        model: torch.nn.Module,
        params: dict[str, torch.Tensor],
    ) -> str:
        buf = io.BytesIO()
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "physical_params": {k: v.detach().cpu() for k, v in params.items()},
        }
        torch.save(state, buf)
        key = f"checkpoints/{self._simulation_id}/model_latest.pt"
        self._store.put_bytes(key, buf.getvalue())
        self.latest_checkpoint_key = key
        return key

    def on_epoch_end(
        self,
        metrics: TrainingEpochMetrics,
        model: torch.nn.Module,
        params: dict[str, torch.Tensor],
    ) -> None:
        if metrics.epoch % self._interval == 0 or metrics.epoch == metrics.total_epochs:
            self.save_now(metrics.epoch, model, params)

    def on_run_complete(self, result: TrainingResult) -> None:
        return None


class DivergenceGuardObserver:
    """Detects NaN/Inf or severe loss spikes early during PINN optimization."""

    def __init__(self, spike_ratio: float | None = None) -> None:
        self._spike_ratio = spike_ratio or ConfigManager.get_instance().settings.solver.divergence_spike_ratio
        self._ema_loss: float | None = None

    def on_epoch_end(
        self,
        metrics: TrainingEpochMetrics,
        model: torch.nn.Module,
        params: dict[str, torch.Tensor],
    ) -> None:
        loss = metrics.loss_total
        if not math.isfinite(loss):
            raise PhysicsDivergenceError(f"Non-finite loss encountered at epoch {metrics.epoch}: {loss}.")
        if self._ema_loss is None:
            self._ema_loss = loss
            return
        if metrics.epoch > 20 and loss > max(1.0, self._ema_loss * self._spike_ratio):
            raise PhysicsDivergenceError(
                f"Loss diverged at epoch {metrics.epoch}: {loss:.4f} exceeded {self._spike_ratio}x baseline {self._ema_loss:.4f}."
            )
        self._ema_loss = 0.9 * self._ema_loss + 0.1 * loss

    def on_run_complete(self, result: TrainingResult) -> None:
        return None
