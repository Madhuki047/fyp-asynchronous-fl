"""Versioned asynchronous model aggregation without round barriers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import torch
from torch import Tensor, nn


def clone_state_dict(state: Mapping[str, Tensor]) -> Dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in state.items()}


@dataclass(frozen=True)
class ClientUpdate:
    update_id: str
    client_id: str
    base_version: int
    parameters: Dict[str, Tensor]
    num_examples: int
    simulated_arrival_time: float


@dataclass(frozen=True)
class UpdateResult:
    update_id: str
    status: str
    accepted: bool
    server_version_before: int
    server_version_after: int
    staleness: int | None
    aggregation_weight: float | None
    reason: str | None = None


class AsyncAggregationServer:
    """Accept and apply client updates independently as they arrive."""

    def __init__(self, model: nn.Module, base_coefficient: float = 0.5) -> None:
        if not 0.0 < base_coefficient <= 1.0:
            raise ValueError("base_coefficient must satisfy 0 < alpha <= 1")
        self._global_parameters = clone_state_dict(model.state_dict())
        self.base_coefficient = float(base_coefficient)
        self.version = 0
        self._accepted_update_ids: set[str] = set()
        self._seen_update_ids: set[str] = set()
        self._clients: Dict[str, int] = {}
        self.history: list[UpdateResult] = []

    def register_client(self, client_id: str, num_examples: int) -> None:
        if client_id in self._clients:
            raise ValueError(f"client already registered: {client_id}")
        if num_examples < 1:
            raise ValueError("num_examples must be positive")
        self._clients[client_id] = num_examples

    def download_model(self, client_id: str) -> tuple[Dict[str, Tensor], int]:
        if client_id not in self._clients:
            raise ValueError(f"unknown client: {client_id}")
        return clone_state_dict(self._global_parameters), self.version

    @property
    def global_parameters(self) -> Dict[str, Tensor]:
        return clone_state_dict(self._global_parameters)

    def receive_update(self, update: ClientUpdate) -> UpdateResult:
        before = self.version
        if update.update_id in self._seen_update_ids:
            result = UpdateResult(update.update_id, "rejected_duplicate", False, before, before, None, None, "duplicate update ID")
            self.history.append(result)
            return result
        self._seen_update_ids.add(update.update_id)
        if update.client_id not in self._clients:
            result = UpdateResult(update.update_id, "rejected_unknown_client", False, before, before, None, None, "unknown client")
            self.history.append(result)
            return result
        if update.num_examples < 1:
            result = UpdateResult(update.update_id, "rejected_invalid_examples", False, before, before, None, None, "invalid example count")
            self.history.append(result)
            return result
        if update.base_version < 0:
            result = UpdateResult(update.update_id, "rejected_negative_version", False, before, before, None, None, "base version must be non-negative")
            self.history.append(result)
            return result
        if update.base_version > self.version:
            result = UpdateResult(update.update_id, "rejected_future_version", False, before, before, None, None, "base version is ahead of server")
            self.history.append(result)
            return result
        if set(update.parameters) != set(self._global_parameters):
            result = UpdateResult(update.update_id, "rejected_parameter_keys", False, before, before, None, None, "parameter keys do not match")
            self.history.append(result)
            return result
        for name, current in self._global_parameters.items():
            candidate = update.parameters[name]
            if candidate.shape != current.shape or candidate.dtype != current.dtype or not torch.isfinite(candidate).all():
                result = UpdateResult(update.update_id, "rejected_parameter_shape", False, before, before, None, None, f"invalid parameter: {name}")
                self.history.append(result)
                return result

        staleness = self.version - update.base_version
        weight = self.base_coefficient / (1.0 + staleness)
        self._global_parameters = {
            name: (1.0 - weight) * current + weight * update.parameters[name]
            for name, current in self._global_parameters.items()
        }
        self.version += 1
        self._accepted_update_ids.add(update.update_id)
        result = UpdateResult(update.update_id, "accepted", True, before, self.version, staleness, weight)
        self.history.append(result)
        return result
