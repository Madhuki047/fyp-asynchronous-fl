"""Create isolated Stage 4 tables, figures and findings from formal FL runs.

This script is deliberately separate from the Flower runner and dashboard.  It
reads completed run manifests/events and the existing centralised metrics, and
does not alter either evidence set.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "loss"]
SCENARIOS = ["A", "B", "C", "D"]
SEEDS = [2026, 2027, 2028]


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_runs(root: Path) -> list[dict]:
    runs = []
    for manifest_path in sorted(root.glob("scenario_*/run_manifest.json")):
        manifest = read_json(manifest_path)
        events = load_events(manifest_path.parent / "events.jsonl")
        accepted = [e for e in events if e.get("event") == "update_accepted"]
        test_events = [e for e in events if e.get("event") == "final_test_evaluation"]
        last = accepted[-1] if accepted else {}
        final_test = test_events[-1] if test_events else {}
        elapsed_values = [e.get("elapsed_seconds") for e in events if e.get("elapsed_seconds") is not None]
        elapsed = max(elapsed_values, default=0.0)
        completed_jobs = sum(1 for e in events if e.get("event") == "training_job_completed")
        delays = [e.get("delay_seconds", e.get("communication_delay_seconds")) for e in events if e.get("event") == "communication_delay"]
        delays = [float(x) for x in delays if x is not None]
        recoveries = [e for e in events if e.get("event") == "recovery_completed"]
        recovery_values = [e.get("reconnection_to_first_accepted_update_seconds", e.get("recovery_latency_seconds")) for e in recoveries]
        recovery_values = [float(x) for x in recovery_values if x is not None]
        run = {
            "run_id": manifest_path.parent.name,
            "scenario": manifest["scenario"]["scenario"],
            "seed": manifest["seed"],
            "partition_seed": manifest["partition_seed"],
            "status": manifest.get("status"),
            "accepted_updates": len(accepted),
            "accepted_updates_manifest": manifest.get("accepted_updates"),
            "elapsed_seconds": elapsed,
            "base_coefficient": manifest.get("base_coefficient"),
            "buffered_updates": manifest.get("buffered_updates", 0),
            "rejected_updates": sum(1 for e in events if e.get("event") == "update_rejected"),
            "completed_training_jobs": completed_jobs,
            "completed_training_jobs_manifest": sum(manifest.get("completed_training_jobs_by_client", {}).values()),
            "training_sample_exposure_estimate": completed_jobs * sum(manifest.get("client_partition_sizes", {}).values()) / 3,
            "estimated_communication_bytes": manifest.get("estimated_communication_bytes"),
            "estimated_model_bytes_per_direction": manifest.get("estimated_model_bytes_per_direction"),
            "accepted_updates_per_second": len(accepted) / elapsed if elapsed else None,
            "mean_computation_seconds": float(np.mean([e["computation_seconds"] for e in accepted])) if accepted else None,
            "mean_staleness": float(np.mean([e["staleness"] for e in accepted])) if accepted else None,
            "mean_aggregation_weight": float(np.mean([e["aggregation_weight"] for e in accepted])) if accepted else None,
            "recovery_count": len(recoveries),
            "recovery_latency_mean_seconds": float(np.mean(recovery_values)) if recovery_values else None,
            "recovery_latency_values_seconds": recovery_values,
            "delay_total_injected_seconds": float(sum(delays)) if delays else 0.0,
            "delay_event_count": len(delays),
            "final_validation_accuracy": last.get("validation_accuracy"),
            "final_validation_loss": last.get("validation_loss"),
            "final_validation_precision": last.get("validation_precision"),
            "final_validation_recall": last.get("validation_recall"),
            "final_validation_f1": last.get("validation_f1"),
            "final_validation_roc_auc": last.get("validation_roc_auc"),
            "final_validation_pr_auc": last.get("validation_pr_auc"),
            "final_test_accuracy": final_test.get("test_accuracy"),
            "final_test_loss": final_test.get("test_loss"),
            "final_test_precision": final_test.get("test_precision"),
            "final_test_recall": final_test.get("test_recall"),
            "final_test_f1": final_test.get("test_f1"),
            "final_test_roc_auc": final_test.get("test_roc_auc"),
            "final_test_pr_auc": final_test.get("test_pr_auc"),
            "events": events,
            "accepted": accepted,
            "manifest": manifest,
        }
        for client, count in manifest.get("accepted_updates_by_client", {}).items():
            run[f"accepted_{client}"] = count
        runs.append(run)
    return runs


def aggregate(rows: list[dict], prefix: str) -> list[dict]:
    output = []
    for scenario in SCENARIOS:
        subset = [r for r in rows if r["scenario"] == scenario]
        record = {"scenario": scenario, "n": len(subset)}
        for metric in METRICS:
            values = [r.get(f"{prefix}{metric}") if prefix else r.get(metric) for r in subset]
            values = [float(v) for v in values if v is not None]
            record[f"{metric}_mean"] = float(np.mean(values)) if values else None
            record[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        for metric in ["elapsed_seconds", "mean_staleness", "mean_aggregation_weight", "mean_computation_seconds", "accepted_updates_per_second", "recovery_latency_mean_seconds"]:
            values = [r.get(metric) for r in subset]
            values = [float(v) for v in values if v is not None]
            record[f"{metric}_mean"] = float(np.mean(values)) if values else None
            record[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        output.append(record)
    return output


def equal_updates(runs: list[dict], points: list[int]) -> list[dict]:
    rows = []
    for run in runs:
        for point in points:
            accepted = run["accepted"]
            event = accepted[point - 1] if len(accepted) >= point else None
            row = {"run_id": run["run_id"], "scenario": run["scenario"], "seed": run["seed"], "accepted_update_point": point, "eligible": event is not None}
            if event:
                row.update({"elapsed_seconds": event.get("elapsed_seconds"), "validation_accuracy": event.get("validation_accuracy"), "validation_loss": event.get("validation_loss"), "validation_f1": event.get("validation_f1"), "validation_roc_auc": event.get("validation_roc_auc"), "validation_pr_auc": event.get("validation_pr_auc"), "staleness": event.get("staleness"), "aggregation_weight": event.get("aggregation_weight")})
            rows.append(row)
    return rows


def equal_time(runs: list[dict], points: list[float]) -> list[dict]:
    rows = []
    for run in runs:
        for point in points:
            eligible_run = run["elapsed_seconds"] >= point
            candidates = [e for e in run["accepted"] if e.get("elapsed_seconds", math.inf) <= point]
            event = candidates[-1] if candidates else None
            row = {"run_id": run["run_id"], "scenario": run["scenario"], "seed": run["seed"], "time_point_seconds": point, "run_reached_time": eligible_run, "observation_available": event is not None, "strict_active_observation": bool(eligible_run and event)}
            if event:
                row.update({"observed_update": event.get("server_version_after"), "observed_elapsed_seconds": event.get("elapsed_seconds"), "validation_accuracy": event.get("validation_accuracy"), "validation_loss": event.get("validation_loss"), "validation_f1": event.get("validation_f1"), "validation_roc_auc": event.get("validation_roc_auc"), "validation_pr_auc": event.get("validation_pr_auc")})
            rows.append(row)
    return rows


def save_figures(runs: list[dict], aggregate_rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "figure.dpi": 160})
    colours = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#d62728"}
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for scenario in SCENARIOS:
        values = [r["final_test_accuracy"] for r in runs if r["scenario"] == scenario]
        x = [scenario] * len(values)
        ax.scatter(x, values, color=colours[scenario], s=34, alpha=.85)
        mean = np.mean(values)
        ax.errorbar(scenario, mean, yerr=np.std(values, ddof=1), color="black", marker="_", capsize=4)
    ax.set(title="Held-out test accuracy by scenario", ylabel="Accuracy", ylim=(0, 1)); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(out / "test_accuracy_by_scenario.png", dpi=220); fig.savefig(out / "test_accuracy_by_scenario.svg"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for scenario in SCENARIOS:
        subset = [r for r in runs if r["scenario"] == scenario][0]
        events = subset["accepted"]
        axes[0].plot([e["server_version_after"] for e in events], [e["validation_accuracy"] for e in events], label=scenario, color=colours[scenario])
        axes[1].plot([e["server_version_after"] for e in events], [e["validation_loss"] for e in events], label=scenario, color=colours[scenario])
    for ax, title, ylabel in [(axes[0], "Validation accuracy by accepted update", "Accuracy"), (axes[1], "Validation loss by accepted update", "Loss")]:
        ax.set(title=title, xlabel="Accepted global update", ylabel=ylabel); ax.set_xticks([0, 10, 20, 30]); ax.grid(alpha=.25); ax.legend(title="Scenario", ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(out / "validation_convergence.png", dpi=220); fig.savefig(out / "validation_convergence.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for scenario in SCENARIOS:
        values = [r["mean_staleness"] for r in runs if r["scenario"] == scenario]
        ax.scatter([scenario] * len(values), values, color=colours[scenario], s=34)
    ax.set(title="Mean update staleness", xlabel="Scenario", ylabel="Version-based staleness"); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(out / "staleness_by_scenario.png", dpi=220); fig.savefig(out / "staleness_by_scenario.svg"); plt.close(fig)


def write_findings(runs: list[dict], aggregate_rows: list[dict], out: Path) -> None:
    lines = ["# Formal Stage 4 findings and limitations", "", "This document is generated from the 12 completed Stage 3 runs. Values are descriptive; n=3 per scenario and no significance claims are made.", "", "## Scope", "", "The campaigns used the frozen Flower implementation, official PneumoniaMNIST splits, partition seed 2026, seeds 2026–2028, one local epoch, batch size 32, Adam at 0.001, CPU execution, alpha=0.5, 30 accepted updates (10/client cap), and 60 seconds maximum duration. Held-out test evaluation was performed once at the final run state.", "", "## Interpretation", "", "Scenario A is the fixed-delay asynchronous reference. B changes application-level one-way delay; C adds the predefined client_1 disconnection schedule; D combines those conditions. Update arrival order remains runtime-observed under Flower/Ray, so identical seeds do not guarantee identical asynchronous ordering.", "", "Mean ± sample SD tables and individual-run evidence are in the CSV/JSON files in this directory. Average Precision (AP) is sklearn `average_precision_score`; it is not described as trapezoidal PR-curve integration.", "", "## Measurement definitions", "", "- Validation metrics are recorded after each accepted update; test metrics are held-out and recorded once at final state.", "- Staleness is `server_version_before - client_base_version`; aggregation weight is `0.5 / (1 + staleness)`.", "- Recovery latency is the recorded interval from reconnection to the first accepted resumed update; recovery episodes are counted from `recovery_completed` events.", "- Computation duration is the client-reported local training duration. Elapsed duration is observed wall-clock time in the run records.", "- Communication bytes are estimated tensor payload bytes from recorded model exchanges; protocol framing, transport overhead and physical network traffic are not measured. Delay totals are injected application-level delays, not network measurements.", "", "## Limitations", "", "- Only three repetitions per scenario are available; effect sizes are descriptive and uncertainty is substantial.", "- The fixed per-client update cap enforces balanced final participation and therefore does not establish algorithmic fairness.", "- Connectivity is an application-level simulation layered over Flower/Ray, not a physical network failure experiment.", "- PneumoniaMNIST is small and contains exact-image duplicates within the official training and test splits; official splits were preserved and not modified.", "- Equal-time tables use the last genuinely observed accepted-update state at or before each time point. Rows are marked ineligible when a run had not reached the time or had no observation; no interpolation is performed.", "- Centralised and asynchronous FL training budgets differ in optimisation exposure, so their comparison is a predictive reference rather than a synchronous-FL comparison."]
    (out / "findings_and_limitations.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-root", type=Path, default=Path("results/formal_stage3_seeded"))
    parser.add_argument("--central-root", type=Path, default=Path("results/centralised"))
    parser.add_argument("--output", type=Path, default=Path("results/formal_stage4_analysis"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.formal_root)
    if len(runs) != 12:
        raise SystemExit(f"Expected 12 formal runs, found {len(runs)}")
    public_runs = [{k: v for k, v in r.items() if k not in {"events", "accepted", "manifest", "recovery_latency_values_seconds"}} for r in runs]
    write_csv(args.output / "individual_run_summary.csv", public_runs)
    agg = aggregate(runs, "final_test_")
    write_csv(args.output / "scenario_test_summary_mean_sd.csv", agg)
    write_csv(args.output / "equal_update_comparisons.csv", equal_updates(runs, [10, 20, 30]))
    time_rows = equal_time(runs, [10.0, 15.0])
    write_csv(args.output / "equal_time_comparisons.csv", time_rows)
    write_csv(args.output / "staleness_participation_efficiency.csv", public_runs)
    # Centralised evidence is preserved and copied as a normalized comparison table.
    central_rows = []
    for metrics_path in sorted(args.central_root.glob("*/metrics.json")):
        m = read_json(metrics_path); final = m["test_metrics"]
        central_rows.append({"run_id": metrics_path.parent.name, "seed": m["configuration"]["seed"], "accuracy": final["accuracy"], "loss": final["loss"], "precision": final["precision"], "recall": final["recall"], "f1": final["f1"], "roc_auc": final["roc_auc"], "pr_auc": final["pr_auc"], "training_duration_seconds": m["training_duration_seconds"], "evaluation_split": "held_out_test"})
    write_csv(args.output / "centralised_reference_summary.csv", central_rows)
    test_compare = []
    for r in runs:
        test_compare.append({"model_family": "asynchronous_fl", "scenario": r["scenario"], "seed": r["seed"], "split": "held_out_test", "accuracy": r["final_test_accuracy"], "loss": r["final_test_loss"], "precision": r["final_test_precision"], "recall": r["final_test_recall"], "f1": r["final_test_f1"], "roc_auc": r["final_test_roc_auc"], "pr_auc": r["final_test_pr_auc"]})
    for r in central_rows:
        test_compare.append({"model_family": "centralised_reference", "scenario": "centralised", "seed": r["seed"], "split": "held_out_test", "accuracy": r["accuracy"], "loss": r["loss"], "precision": r["precision"], "recall": r["recall"], "f1": r["f1"], "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"]})
    write_csv(args.output / "centralised_vs_fl_comparison.csv", test_compare)
    with (args.output / "formal_runs.json").open("w") as handle:
        json.dump(public_runs, handle, indent=2)
    with (args.output / "equal_time_eligibility.json").open("w") as handle:
        json.dump(time_rows, handle, indent=2)
    save_figures(runs, agg, args.output / "figures")
    write_findings(runs, agg, args.output)
    manifest = {"formal_root": str(args.formal_root), "central_root": str(args.central_root), "output": str(args.output), "runs": [r["run_id"] for r in runs], "commands": [".venv/bin/python experiments/run_async_scenario.py --scenario {A|B|C|D} --seed {2026|2027|2028} --partition-seed 2026 --output-root results/formal_stage3_seeded --max-updates-per-client 10 --run-duration 60 --local-epochs 1 --base-coefficient 0.5 --with-test-evaluation", ".venv/bin/python experiments/analyse_formal_campaign.py"]}
    (args.output / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"runs": len(runs), "output": str(args.output), "time_eligibility": {str(t): sum(1 for x in time_rows if x["time_point_seconds"] == t and x["strict_active_observation"]) for t in [10.0, 15.0]}}, indent=2))


if __name__ == "__main__":
    main()
