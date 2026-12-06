"""Tests for isolated, read-only recorded-run evaluation helpers."""

from src.evaluation.recorded_runs import equal_time_snapshots, equal_update_snapshots, summarise_async_run


def run(run_id: str, count: int) -> dict:
    events = [
        {"event": "update_accepted", "server_version_after": index, "elapsed_seconds": float(index), "validation_accuracy": index / 10, "validation_loss": 1 / index, "staleness": index - 1, "aggregation_weight": 0.5 / index}
        for index in range(1, count + 1)
    ]
    return {"run_id": run_id, "scenario": "A", "seed": 2026, "status": "completed", "events": events, "manifest": {}}


def test_summary_uses_recorded_values_and_counts_updates():
    summary = summarise_async_run(run("one", 2))
    assert summary["accepted_updates"] == 2
    assert summary["global_version"] == 2
    assert summary["final_validation_accuracy"] == 0.2


def test_equal_time_uses_last_observation_without_interpolation():
    snapshots = equal_time_snapshots([run("one", 2)], [1.5])
    assert snapshots[0]["available"] is True
    assert snapshots[0]["observed_elapsed_seconds"] == 1.0
    assert snapshots[0]["accepted_updates"] == 1


def test_equal_updates_is_ineligible_when_any_run_misses_target():
    snapshots = equal_update_snapshots([run("one", 2), run("two", 1)], [2])
    assert all(row["eligible"] is False for row in snapshots)
    assert all(row["accepted_updates"] is None for row in snapshots)

