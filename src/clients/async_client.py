"""Client lifecycle for the deterministic asynchronous simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch
from torch.utils.data import Dataset

from src.models import PneumoniaCNN
from src.server import AsyncAggregationServer, ClientUpdate
from src.simulation import EventScheduler, SimulationEvent
from src.training import fit_local_model


@dataclass
class PendingUpload:
    update: ClientUpdate
    communication_delay: float


class AsyncClient:
    """One client that can train and upload without round synchronisation."""

    def __init__(
        self,
        client_id: str,
        train_dataset: Dataset,
        server: AsyncAggregationServer,
        scheduler: EventScheduler,
        *,
        computation_duration: float,
        communication_delay: float,
        local_epochs: int = 1,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        seed: int = 2026,
        max_updates: int = 1,
    ) -> None:
        if computation_duration < 0 or communication_delay < 0:
            raise ValueError("durations must be non-negative")
        self.client_id = client_id
        self.train_dataset = train_dataset
        self.server = server
        self.scheduler = scheduler
        self.computation_duration = float(computation_duration)
        self.communication_delay = float(communication_delay)
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.max_updates = max_updates
        self.connected = True
        self.participations = 0
        self._pending: Dict[str, PendingUpload] = {}
        self._submitted: set[str] = set()
        self._buffered: Dict[str, PendingUpload] = {}
        self.server.register_client(client_id, len(train_dataset))

    def register_handlers(self) -> None:
        self.scheduler.register_handler(f"{self.client_id}:train", self._handle_train)
        self.scheduler.register_handler(f"{self.client_id}:upload", self._handle_upload)
        self.scheduler.register_handler(f"{self.client_id}:retry", self._handle_retry)

    def start(self, simulated_time: float = 0.0) -> None:
        self.scheduler.schedule(f"{self.client_id}:train:0", f"{self.client_id}:train", simulated_time, {"participation": 0})

    def set_connected(self, connected: bool) -> None:
        self.connected = connected
        self.scheduler.log("connectivity_changed", client_id=self.client_id, connectivity_state="connected" if connected else "disconnected")
        if connected:
            for update_id in list(self._buffered):
                self.scheduler.schedule(f"{update_id}:retry", f"{self.client_id}:retry", self.scheduler.current_time, {"update_id": update_id})

    def _handle_train(self, event: SimulationEvent) -> None:
        participation = int(event.payload["participation"])
        if participation >= self.max_updates:
            return
        parameters, version = self.server.download_model(self.client_id)
        model = PneumoniaCNN()
        model.load_state_dict(parameters)
        self.scheduler.log("model_downloaded", client_id=self.client_id, model_version=version, participation=participation)
        self.scheduler.log("local_training_started", client_id=self.client_id, model_version=version, computation_duration=self.computation_duration, participation=participation)
        result = fit_local_model(
            model,
            self.train_dataset,
            self.train_dataset,
            epochs=self.local_epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            seed=self.seed + participation,
            device="cpu",
        )
        update_id = f"{self.client_id}:update:{participation}"
        update = ClientUpdate(update_id, self.client_id, version, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, len(self.train_dataset), event.simulated_time + self.computation_duration + self.communication_delay)
        self._pending[update_id] = PendingUpload(update, self.communication_delay)
        self.scheduler.log("local_training_completed", client_id=self.client_id, model_version=version, computation_duration=self.computation_duration, training_loss=result.losses[-1], participation=participation)
        self.scheduler.schedule(f"{update_id}:upload", f"{self.client_id}:upload", event.simulated_time + self.computation_duration + self.communication_delay, {"update_id": update_id, "participation": participation})

    def _submit(self, pending: PendingUpload) -> None:
        update = pending.update
        if update.update_id in self._submitted:
            return
        self._submitted.add(update.update_id)
        result = self.server.receive_update(update)
        self.scheduler.log("update_submitted", client_id=self.client_id, update_id=update.update_id, status=result.status, accepted=result.accepted, model_version_before=result.server_version_before, model_version_after=result.server_version_after, staleness=result.staleness, aggregation_weight=result.aggregation_weight, communication_delay=pending.communication_delay)
        self._pending.pop(update.update_id, None)
        self._buffered.pop(update.update_id, None)
        participation = int(update.update_id.rsplit(":", 1)[-1])
        if result.accepted and participation + 1 < self.max_updates:
            next_id = f"{self.client_id}:train:{participation + 1}"
            self.scheduler.schedule(next_id, f"{self.client_id}:train", self.scheduler.current_time, {"participation": participation + 1})

    def _handle_upload(self, event: SimulationEvent) -> None:
        update_id = str(event.payload["update_id"])
        pending = self._pending[update_id]
        self.scheduler.log("upload_arrived", client_id=self.client_id, update_id=update_id, connected=self.connected)
        if self.connected:
            self._submit(pending)
        else:
            self._buffered[update_id] = pending
            self.scheduler.log("update_buffered", client_id=self.client_id, update_id=update_id, status="buffered")

    def _handle_retry(self, event: SimulationEvent) -> None:
        update_id = str(event.payload["update_id"])
        if self.connected and update_id in self._buffered:
            self._submit(self._buffered[update_id])
