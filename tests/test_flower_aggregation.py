"""Unit tests for the Flower-facing asynchronous aggregation rule."""

import pytest
import torch

from src.flower_async.aggregation import FlowerAsyncAggregator


def test_interpolation_weight_tracks_version_staleness_and_increments_once():
    model = torch.nn.Linear(1, 1, bias=False)
    aggregator = FlowerAsyncAggregator(model, base_coefficient=0.8)
    initial = {"weight": torch.ones((1, 1))}
    first = aggregator.apply(update_id="a", base_version=0, parameters=initial)
    second = aggregator.apply(update_id="b", base_version=0, parameters={"weight": initial["weight"] * 2})
    assert (first.accepted, first.staleness, first.weight, first.version_after) == (True, 0, 0.8, 1)
    assert (second.accepted, second.staleness, second.weight, second.version_after) == (True, 1, 0.4, 2)


@pytest.mark.parametrize("base_version", [-1, 2])
def test_invalid_versions_are_rejected_without_version_increment(base_version):
    aggregator = FlowerAsyncAggregator(torch.nn.Linear(1, 1, bias=False))
    result = aggregator.apply(update_id=str(base_version), base_version=base_version, parameters={"weight": torch.ones((1, 1))})
    assert not result.accepted
    assert aggregator.version == 0


def test_duplicate_and_nonfinite_updates_are_rejected():
    aggregator = FlowerAsyncAggregator(torch.nn.Linear(1, 1, bias=False))
    parameters = {"weight": torch.ones((1, 1))}
    assert aggregator.apply(update_id="same", base_version=0, parameters=parameters).accepted
    duplicate = aggregator.apply(update_id="same", base_version=0, parameters=parameters)
    invalid = aggregator.apply(update_id="nan", base_version=1, parameters={"weight": torch.tensor([[float("nan")]])})
    assert duplicate.status == "rejected_duplicate"
    assert invalid.status == "rejected_nonfinite_parameters"
    assert aggregator.version == 1
