"""Tests for deterministic scheduling and asynchronous aggregation."""

import torch
import pytest

from src.models import PneumoniaCNN
from src.server import AsyncAggregationServer, ClientUpdate
from src.simulation import DuplicateEventError, EventScheduler


def test_scheduler_orders_by_time_then_insertion_and_rejects_duplicates():
    def run_once():
        scheduler = EventScheduler()
        seen = []
        scheduler.register_handler("record", lambda event: seen.append((event.simulated_time, event.event_id)))
        scheduler.schedule("late", "record", 2.0)
        scheduler.schedule("first", "record", 1.0)
        scheduler.schedule("second", "record", 1.0)
        with pytest.raises(DuplicateEventError):
            scheduler.schedule("first", "record", 3.0)
        scheduler.run()
        return seen, scheduler.event_log

    first, first_log = run_once()
    second, second_log = run_once()
    assert first == [(1.0, "first"), (1.0, "second"), (2.0, "late")]
    assert first == second
    assert first_log == second_log


def _changed_parameters(model: torch.nn.Module, amount: float):
    return {name: value.detach().clone() + amount for name, value in model.state_dict().items()}


def test_staleness_weight_and_version_increment():
    model = torch.nn.Linear(2, 1, bias=False)
    server = AsyncAggregationServer(model, base_coefficient=0.8)
    server.register_client("fast", 4)
    server.register_client("slow", 4)
    _, initial_version = server.download_model("fast")
    first = server.receive_update(ClientUpdate("fast-0", "fast", initial_version, _changed_parameters(model, 1.0), 4, 1.0))
    assert first.accepted and first.staleness == 0 and first.aggregation_weight == pytest.approx(0.8)
    stale = server.receive_update(ClientUpdate("slow-0", "slow", initial_version, _changed_parameters(model, 2.0), 4, 2.0))
    assert stale.accepted and stale.staleness == 1 and stale.aggregation_weight == pytest.approx(0.4)
    assert server.version == 2
    duplicate = server.receive_update(ClientUpdate("slow-0", "slow", initial_version, _changed_parameters(model, 2.0), 4, 2.0))
    assert duplicate.status == "rejected_duplicate"
    assert server.version == 2


def test_invalid_parameter_shape_is_rejected_without_version_increment():
    model = torch.nn.Linear(2, 1, bias=False)
    server = AsyncAggregationServer(model)
    server.register_client("client", 1)
    malformed = {"weight": torch.zeros((3, 3))}
    result = server.receive_update(ClientUpdate("bad", "client", 0, malformed, 1, 1.0))
    assert result.status == "rejected_parameter_shape"
    assert server.version == 0


def test_buffered_upload_is_retried_once_after_reconnection():
    from torch.utils.data import TensorDataset

    from src.clients import AsyncClient

    dataset = TensorDataset(torch.zeros((4, 1, 28, 28)), torch.tensor([0, 1, 0, 1]))
    model = PneumoniaCNN()
    server = AsyncAggregationServer(model)
    scheduler = EventScheduler()
    client = AsyncClient("client", dataset, server, scheduler, computation_duration=1.0, communication_delay=1.0, max_updates=1)
    client.register_handlers()
    scheduler.register_handler("disconnect", lambda event: client.set_connected(False))
    scheduler.register_handler("reconnect", lambda event: client.set_connected(True))
    client.start()
    scheduler.schedule("disconnect-at-0.5", "disconnect", 0.5)
    scheduler.schedule("reconnect-at-3", "reconnect", 3.0)
    scheduler.run()
    assert server.version == 1
    assert len([item for item in server.history if item.accepted]) == 1


def test_fast_update_is_accepted_while_slow_client_is_still_training():
    model = torch.nn.Linear(1, 1, bias=False)
    server = AsyncAggregationServer(model, base_coefficient=0.5)
    server.register_client("fast", 1)
    server.register_client("slow", 1)
    scheduler = EventScheduler()
    def accept_fast(event):
        result = server.receive_update(ClientUpdate("fast-0", "fast", 0, _changed_parameters(model, 1.0), 1, event.simulated_time))
        scheduler.log("update_submitted", client_id="fast", update_id="fast-0", accepted=result.accepted, model_version_after=result.server_version_after)

    scheduler.register_handler("fast_upload", accept_fast)
    scheduler.register_handler("slow_training_complete", lambda event: scheduler.log("slow_still_training_finished"))
    scheduler.schedule("fast-arrival", "fast_upload", 2.0)
    scheduler.schedule("slow-finished", "slow_training_complete", 10.0)
    scheduler.run()
    assert server.version == 1
    accepted = [record for record in scheduler.event_log if record["event_type"] == "update_submitted"]
    assert accepted == [{"simulated_time": 2.0, "event_type": "update_submitted", "client_id": "fast", "update_id": "fast-0", "accepted": True, "model_version_after": 1}]
    assert scheduler.current_time == 10.0

