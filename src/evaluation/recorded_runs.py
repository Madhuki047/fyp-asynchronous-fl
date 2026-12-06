"""Read-only summaries and fair comparison snapshots for recorded runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    return value if isinstance(value, dict) else {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def accepted_events(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in events if row.get("event") == "update_accepted"]


def _mean(values: Iterable[Any]) -> float | None:
    numeric = [float(value) for value in values if isinstance(value, (int, float))]
    return sum(numeric) / len(numeric) if numeric else None


def load_automated_runs(root: Path) -> list[dict[str, Any]]:
    """Load automated scenario runs without modifying any file."""
    runs: list[dict[str, Any]] = []
    for events_path in sorted(root.glob("scenario_*/events.jsonl")):
        directory = events_path.parent
        manifest_path = directory / "run_manifest.json"
        scenario_path = directory / "scenario.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        scenario = read_json(scenario_path) if scenario_path.exists() else {}
        events = read_jsonl(events_path)
        scenario_id = str(scenario.get("scenario") or manifest.get("scenario", {}).get("scenario") or directory.name)
        runs.append({
            "run_id": directory.name,
            "kind": "asynchronous_fl",
            "scenario": scenario_id,
            "seed": manifest.get("seed"),
            "status": manifest.get("status", "unknown"),
            "directory": str(directory),
            "manifest": manifest,
            "scenario_profile": scenario,
            "events": events,
        })
    return runs


def load_centralised_runs(root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for metrics_path in sorted(root.glob("*/metrics.json")):
        directory = metrics_path.parent
        metrics = read_json(metrics_path)
        configuration = metrics.get("configuration", {})
        runs.append({
            "run_id": directory.name,
            "kind": "centralised",
            "scenario": "centralised_reference",
            "seed": configuration.get("seed"),
            "status": "completed",
            "directory": str(directory),
            "metrics": metrics,
        })
    return runs


def summarise_async_run(run: dict[str, Any]) -> dict[str, Any]:
    events = run.get("events", [])
    accepted = accepted_events(events)
    manifest = run.get("manifest", {})
    staleness = [row.get("staleness") for row in accepted]
    weights = [row.get("aggregation_weight") for row in accepted]
    computation = [row.get("computation_seconds") for row in accepted]
    delays = [row.get("communication_delay_seconds") for row in events]
    recoveries = [
        row.get("reconnection_to_first_accepted_update_seconds")
        for row in events
        if row.get("event") == "recovery_completed"
        and isinstance(row.get("reconnection_to_first_accepted_update_seconds"), (int, float))
    ]
    last = accepted[-1] if accepted else {}
    elapsed = [row.get("elapsed_seconds") for row in events if isinstance(row.get("elapsed_seconds"), (int, float))]
    return {
        "run_id": run.get("run_id"),
        "kind": run.get("kind"),
        "scenario": run.get("scenario"),
        "seed": run.get("seed"),
        "status": run.get("status"),
        "accepted_updates": len(accepted),
        "global_version": last.get("server_version_after", 0),
        "elapsed_seconds": max(elapsed) if elapsed else None,
        "final_validation_accuracy": last.get("validation_accuracy"),
        "final_validation_loss": last.get("validation_loss"),
        "final_validation_f1": last.get("validation_f1"),
        "final_validation_roc_auc": last.get("validation_roc_auc"),
        "final_validation_pr_auc": last.get("validation_pr_auc"),
        "mean_staleness": _mean(staleness),
        "mean_aggregation_weight": _mean(weights),
        "mean_computation_seconds": _mean(computation),
        "communication_delay_events": len(delays),
        "estimated_communication_bytes": manifest.get("estimated_communication_bytes"),
        "buffered_updates": manifest.get("buffered_updates", 0),
        "mean_recovery_latency_seconds": _mean(recoveries),
        "recovery_count": len(recoveries),
    }


def _accepted_at_or_before_time(events: list[dict[str, Any]], seconds: float) -> dict[str, Any] | None:
    candidates = [
        row for row in accepted_events(events)
        if isinstance(row.get("elapsed_seconds"), (int, float)) and row["elapsed_seconds"] <= seconds
    ]
    return candidates[-1] if candidates else None


def equal_time_snapshots(runs: Iterable[dict[str, Any]], time_points: Iterable[float]) -> list[dict[str, Any]]:
    """Return last-observed accepted-update metrics at each common time point.

    No interpolation is performed. A row is marked unavailable when a run has
    not accepted an update by the requested elapsed time.
    """
    output: list[dict[str, Any]] = []
    for seconds in time_points:
        for run in runs:
            row = _accepted_at_or_before_time(run.get("events", []), float(seconds))
            output.append({
                "comparison": "equal_elapsed_time",
                "requested_elapsed_seconds": float(seconds),
                "run_id": run.get("run_id"),
                "scenario": run.get("scenario"),
                "seed": run.get("seed"),
                "available": row is not None,
                "observed_elapsed_seconds": row.get("elapsed_seconds") if row else None,
                "accepted_updates": row.get("server_version_after") if row else None,
                "validation_accuracy": row.get("validation_accuracy") if row else None,
                "validation_loss": row.get("validation_loss") if row else None,
            })
    return output


def equal_update_snapshots(runs: Iterable[dict[str, Any]], accepted_counts: Iterable[int]) -> list[dict[str, Any]]:
    """Return equal-update rows only when every run reaches that count."""
    runs = list(runs)
    output: list[dict[str, Any]] = []
    for target in accepted_counts:
        indexed = {run.get("run_id"): accepted_events(run.get("events", [])) for run in runs}
        eligible = bool(runs) and all(len(rows) >= target for rows in indexed.values())
        for run in runs:
            row = indexed[run.get("run_id")][target - 1] if eligible and target > 0 else None
            output.append({
                "comparison": "equal_accepted_updates",
                "requested_accepted_updates": target,
                "eligible": eligible,
                "run_id": run.get("run_id"),
                "scenario": run.get("scenario"),
                "seed": run.get("seed"),
                "accepted_updates": target if row else None,
                "elapsed_seconds": row.get("elapsed_seconds") if row else None,
                "validation_accuracy": row.get("validation_accuracy") if row else None,
                "validation_loss": row.get("validation_loss") if row else None,
                "staleness": row.get("staleness") if row else None,
                "aggregation_weight": row.get("aggregation_weight") if row else None,
            })
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

