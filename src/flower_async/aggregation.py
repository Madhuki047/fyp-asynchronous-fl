"""Validated, version-aware asynchronous aggregation used by the Flower app."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from src.server.async_server import clone_state_dict


@dataclass(frozen=True)
class FlowerUpdateResult:
    update_id: str
    accepted: bool
    status: str
    version_before: int
    version_after: int
    staleness: int | None = None
    weight: float | None = None
    reason: str | None = None


class FlowerAsyncAggregator:
    """Apply one independent Flower reply at a time.

    For server version ``v`` and client base version ``b``,
    ``s = v - b`` and ``w = alpha/(1+s)``.  The update is
    ``G_next = (1-w)G_current + w C``.  ``alpha`` is fixed for an experiment,
    lies in ``(0, 1]``, and is the maximum contribution of a fresh update.
    """

    def __init__(self, model: nn.Module, base_coefficient: float = 0.5) -> None:
        if not 0.0 < base_coefficient <= 1.0:
            raise ValueError("base_coefficient must satisfy 0 < alpha <= 1")
        self.parameters = clone_state_dict(model.state_dict())
        self.base_coefficient = float(base_coefficient)
        self.version = 0
        self.seen_update_ids: set[str] = set()

    def apply(
        self,
        *,
        update_id: str,
        base_version: int,
        parameters: Mapping[str, Tensor],
    ) -> FlowerUpdateResult:
        before = self.version
        if update_id in self.seen_update_ids:
            return FlowerUpdateResult(update_id, False, "rejected_duplicate", before, before, reason="duplicate update ID")
        self.seen_update_ids.add(update_id)
        if base_version < 0:
            return FlowerUpdateResult(update_id, False, "rejected_negative_version", before, before, reason="negative base version")
        if base_version > before:
            return FlowerUpdateResult(update_id, False, "rejected_future_version", before, before, reason="base version is ahead of server")
        if set(parameters) != set(self.parameters):
            return FlowerUpdateResult(update_id, False, "rejected_parameter_keys", before, before, reason="parameter keys do not match")
        for name, current in self.parameters.items():
            candidate = parameters[name]
            if candidate.shape != current.shape or candidate.dtype != current.dtype:
                return FlowerUpdateResult(update_id, False, "rejected_parameter_shape", before, before, reason=name)
            if not torch.isfinite(candidate).all():
                return FlowerUpdateResult(update_id, False, "rejected_nonfinite_parameters", before, before, reason=name)
        staleness = before - base_version
        weight = self.base_coefficient / (1.0 + staleness)
        self.parameters = {
            name: (1.0 - weight) * current + weight * parameters[name]
            for name, current in self.parameters.items()
        }
        self.version += 1
        return FlowerUpdateResult(update_id, True, "accepted", before, self.version, staleness, weight)
