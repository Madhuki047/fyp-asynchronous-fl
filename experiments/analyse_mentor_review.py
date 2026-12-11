"""Create isolated mentor-review analysis from completed formal FL records.

This script reads the existing formal JSONL events, manifests and centralised
metrics only. It writes new convergence, verification and methodology outputs
to a separate directory and never changes the source evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCENARIOS = ["A", "B", "C", "D"]
SEEDS = [2026, 2027, 2028]
COLOURS = {"A": "#2563eb", "B": "#0f766e", "C": "#b45309", "D": "#dc2626"}
LABELS = {
    "A": "A · Normal connectivity",
    "B": "B · Variable delays",
    "C": "C · Disconnection / reconnection",
    "D": "D · Delays + disconnection",
}
TEST_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "loss"]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric(value: object) -> float:
    return float(value)


def load_formal(root: Path) -> tuple[list[dict], dict]:
    runs = []
    audit = {"expected_runs": 12, "runs": [], "errors": []}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            directory = root / f"scenario_{scenario}_seed_{seed}"
            events_path = directory / "events.jsonl"
            manifest_path = directory / "run_manifest.json"
            if not events_path.exists() or not manifest_path.exists():
                audit["errors"].append(f"Missing evidence for {scenario} seed {seed}")
                continue
            manifest = read_json(manifest_path)
            events = read_jsonl(events_path)
            accepted = [event for event in events if event.get("event") == "update_accepted"]
            missing = []
            for index, event in enumerate(accepted, start=1):
                for field in ("server_version_after", "validation_accuracy", "validation_loss"):
                    if field not in event or event[field] is None:
                        missing.append(f"update {index}: {field}")
            final_test = next((event for event in reversed(events) if event.get("event") == "final_test_evaluation"), None)
            audit_run = {
                "scenario": scenario,
                "seed": seed,
                "status": manifest.get("status"),
                "accepted_updates": len(accepted),
                "per_update_validation_accuracy": len(accepted) == 30 and not any("validation_accuracy" in item for item in missing),
                "per_update_validation_loss": len(accepted) == 30 and not any("validation_loss" in item for item in missing),
                "final_test_event": final_test is not None,
                "missing_fields": missing,
            }
            audit["runs"].append(audit_run)
            runs.append({"scenario": scenario, "seed": seed, "directory": directory, "manifest": manifest, "events": events, "accepted": accepted, "final_test": final_test})
    audit["complete"] = len(runs) == 12 and not audit["errors"] and all(item["accepted_updates"] == 30 and not item["missing_fields"] for item in audit["runs"])
    return runs, audit


def aggregate_convergence(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    seed_rows = []
    aggregate_rows = []
    for run in runs:
        for event in run["accepted"]:
            seed_rows.append({
                "scenario": run["scenario"],
                "seed": run["seed"],
                "accepted_update": int(event["server_version_after"]),
                "validation_accuracy": numeric(event["validation_accuracy"]),
                "validation_loss": numeric(event["validation_loss"]),
            })
    for scenario in SCENARIOS:
        for update in range(1, 31):
            rows = [row for row in seed_rows if row["scenario"] == scenario and row["accepted_update"] == update]
            accuracies = [row["validation_accuracy"] for row in rows]
            losses = [row["validation_loss"] for row in rows]
            aggregate_rows.append({
                "scenario": scenario,
                "scenario_label": LABELS[scenario],
                "accepted_update": update,
                "n_repetitions": len(rows),
                "validation_accuracy_mean": float(np.mean(accuracies)) if accuracies else None,
                "validation_accuracy_min": float(np.min(accuracies)) if accuracies else None,
                "validation_accuracy_max": float(np.max(accuracies)) if accuracies else None,
                "validation_loss_mean": float(np.mean(losses)) if losses else None,
                "validation_loss_min": float(np.min(losses)) if losses else None,
                "validation_loss_max": float(np.max(losses)) if losses else None,
            })
    return seed_rows, aggregate_rows


def plot_convergence(aggregate_rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 13, "axes.labelsize": 11, "figure.dpi": 160})

    def draw(metric: str, ylabel: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(8.4, 5.0))
        for scenario in SCENARIOS:
            rows = [row for row in aggregate_rows if row["scenario"] == scenario]
            x = np.array([row["accepted_update"] for row in rows])
            mean = np.array([row[f"validation_{metric}_mean"] for row in rows])
            lower = np.array([row[f"validation_{metric}_min"] for row in rows])
            upper = np.array([row[f"validation_{metric}_max"] for row in rows])
            ax.plot(x, mean, color=COLOURS[scenario], linewidth=2.2, label=LABELS[scenario])
            ax.fill_between(x, lower, upper, color=COLOURS[scenario], alpha=0.14, linewidth=0)
        ax.set_title(f"Aggregated validation {metric} across formal asynchronous FL runs")
        ax.set_xlabel("Accepted global update")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, 30)
        if metric == "accuracy":
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.grid(alpha=0.25)
        ax.legend(title="Scenario · n=3 seeds (2026–2028)", frameon=False, loc="best")
        ax.text(0.01, -0.16, "Line: mean across three seeds · shaded band: observed minimum–maximum across seeds · no interpolation or smoothing", transform=ax.transAxes, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(output / f"{filename}.png", dpi=300, bbox_inches="tight")
        fig.savefig(output / f"{filename}.svg", bbox_inches="tight")
        plt.close(fig)

    draw("accuracy", "Global validation accuracy", "aggregated_validation_accuracy")
    draw("loss", "Global validation loss", "aggregated_validation_loss")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for axis, metric, ylabel in zip(axes, ("accuracy", "loss"), ("Global validation accuracy", "Global validation loss")):
        for scenario in SCENARIOS:
            rows = [row for row in aggregate_rows if row["scenario"] == scenario]
            x = np.array([row["accepted_update"] for row in rows])
            mean = np.array([row[f"validation_{metric}_mean"] for row in rows])
            lower = np.array([row[f"validation_{metric}_min"] for row in rows])
            upper = np.array([row[f"validation_{metric}_max"] for row in rows])
            axis.plot(x, mean, color=COLOURS[scenario], linewidth=2, label=LABELS[scenario])
            axis.fill_between(x, lower, upper, color=COLOURS[scenario], alpha=0.14, linewidth=0)
        axis.set_title(f"Validation {metric}")
        axis.set_xlabel("Accepted global update")
        axis.set_ylabel(ylabel)
        axis.set_xlim(1, 30)
        axis.set_xticks([1, 10, 20, 30])
        if metric == "accuracy":
            axis.set_ylim(0, 1)
            axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
        axis.grid(alpha=0.25)
    axes[1].legend(title="Scenario · n=3 seeds", frameon=False, loc="best")
    fig.suptitle("Aggregated convergence of the asynchronous FL evaluation", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.01, "Mean trajectories with observed min–max bands across seeds 2026–2028. Existing individual seed-2026 traces are separate evidence.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(output / "aggregated_convergence_combined.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / "aggregated_convergence_combined.svg", bbox_inches="tight")
    plt.close(fig)


def verify_predictive_metrics(runs: list[dict], central_root: Path) -> tuple[list[dict], dict]:
    rows = []
    verification = {"positive_class": {"label": 1, "meaning": "Pneumonia", "score_definition": "positive-class probability"}, "asynchronous_runs": [], "centralised_runs": [], "metrics": TEST_METRICS}
    for run in runs:
        event = run["final_test"] or {}
        record = {"model_family": "asynchronous_fl", "scenario": run["scenario"], "seed": run["seed"], "split": "held_out_test", "confusion_matrix": json.dumps(event.get("test_confusion_matrix")), "confusion_matrix_shape": str(np.asarray(event.get("test_confusion_matrix")).shape)}
        for metric in TEST_METRICS:
            record[metric] = event.get(f"test_{metric}")
        rows.append(record)
        verification["asynchronous_runs"].append({"scenario": run["scenario"], "seed": run["seed"], "available_metrics": [metric for metric in TEST_METRICS if event.get(f"test_{metric}") is not None], "confusion_matrix": event.get("test_confusion_matrix")})
    for metrics_path in sorted(central_root.glob("*/metrics.json")):
        payload = read_json(metrics_path)
        metrics = payload.get("test_metrics", {})
        record = {"model_family": "centralised_reference", "scenario": "centralised", "seed": payload.get("configuration", {}).get("seed"), "split": "held_out_test", "confusion_matrix": json.dumps(metrics.get("confusion_matrix")), "confusion_matrix_shape": str(np.asarray(metrics.get("confusion_matrix")).shape)}
        for metric in TEST_METRICS:
            record[metric] = metrics.get(metric)
        rows.append(record)
        verification["centralised_runs"].append({"seed": record["seed"], "available_metrics": [metric for metric in TEST_METRICS if metrics.get(metric) is not None], "confusion_matrix": metrics.get("confusion_matrix")})
    for family in ("asynchronous_runs", "centralised_runs"):
        for item in verification[family]:
            item["all_required_metrics_available"] = set(item["available_metrics"]) == set(TEST_METRICS)
            item["confusion_matrix_is_2x2"] = np.asarray(item["confusion_matrix"]).shape == (2, 2)
    return rows, verification


def write_supporting_definitions(output: Path, audit: dict, verification: dict) -> None:
    (output / "resource_cost_definitions.md").write_text(
        """# Resource and evaluation definitions

- **Elapsed execution time (measured):** observed wall-clock seconds recorded from the server process start until the final recorded event. It includes local computation, Flower/Ray scheduling and configured application-level delay effects.
- **Client computation time (measured):** the client-reported `computation_seconds` for a completed local training job. It excludes the simulated communication delay applied by the server/application layer.
- **Accepted global update (measured event):** one valid client reply accepted by the asynchronous server. The server increments the global model version exactly once for this event.
- **Estimated communication payload (estimated):** tensor payload size calculated from parameter element counts and element sizes for model exchange. It excludes protocol framing, transport overhead and physical network traffic.
- **Injected communication delay (configured/simulated):** application-level delay selected by the scenario profile. It is not a measurement of network latency.
- **Version staleness (derived from recorded versions):** `server_version_before - client_base_version` at update processing time. It is distinct from elapsed time.
- **Recovery latency (measured from recorded events):** time from a reconnection event to the first accepted resumed update, recorded by `reconnection_to_first_accepted_update_seconds`. It describes resumed participation, not restored predictive performance.

The formal records contain all requested per-update validation trajectories and final held-out test metrics. Values are descriptive across three repetitions per scenario.
""", encoding="utf-8")
    (output / "predictive_metrics_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    (output / "record_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def write_alpha_feasibility(output: Path) -> None:
    (output / "alpha_sensitivity_feasibility.md").write_text(
        """# Alpha sensitivity feasibility (read-only assessment)

The aggregation implementation accepts `0 < alpha <= 1`, and `server_app.py`
reads `base_coefficient` from Flower's run configuration. However, the current
`experiments/run_async_scenario.py` only parses `--base-coefficient`; it does
not place that value in the environment or Flower run configuration. The
server therefore falls back to alpha=0.5. Passing `--base-coefficient 0.2` or
`1.0` to the current runner is not a valid sensitivity experiment and must not
be treated as one.

After explicit approval, the smallest safe approach is an isolated runner
change or wrapper that demonstrably propagates the alpha value to the server,
with a new output root such as `results/alpha_sensitivity_D/`. The proposed
commands would then be:

```bash
./.venv/bin/python experiments/run_async_scenario.py --scenario D --seed 2026 --partition-seed 2026 --output-root results/alpha_sensitivity_D/alpha_0_2 --max-updates-per-client 10 --run-duration 60 --local-epochs 1 --base-coefficient 0.2 --with-test-evaluation
./.venv/bin/python experiments/run_async_scenario.py --scenario D --seed 2026 --partition-seed 2026 --output-root results/alpha_sensitivity_D/alpha_0_5 --max-updates-per-client 10 --run-duration 60 --local-epochs 1 --base-coefficient 0.5 --with-test-evaluation
./.venv/bin/python experiments/run_async_scenario.py --scenario D --seed 2026 --partition-seed 2026 --output-root results/alpha_sensitivity_D/alpha_1_0 --max-updates-per-client 10 --run-duration 60 --local-epochs 1 --base-coefficient 1.0 --with-test-evaluation
```

The approved design should run all three alpha values for seeds 2026–2028,
for nine isolated runs, retaining Scenario D's fixed schedule, seeded variable
delays, partitions, model/training settings, 30 accepted updates and 60-second
budget. Compare held-out accuracy, precision, recall, F1-score, ROC-AUC,
Average Precision, loss, convergence, staleness, weights, recovery and
efficiency. Existing alpha=0.5 results can be reused as the middle condition
only if the propagated runner is shown to produce the same configuration,
seed/partition settings and evaluation procedure; a fresh alpha=0.5 rerun is
preferable for a strictly paired sweep but is not authorised by this audit.

Expected compute is approximately three times one Scenario D seed per seed,
or nine runs total; actual duration depends on Flower/Ray scheduling. Output
directories must be unique and the campaign must record the effective alpha in
each manifest. No sensitivity experiment was executed for this review.
""", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-root", type=Path, default=Path("results/formal_stage3_seeded"))
    parser.add_argument("--central-root", type=Path, default=Path("results/centralised"))
    parser.add_argument("--output", type=Path, default=Path("results/mentor_review_analysis"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    runs, audit = load_formal(args.formal_root)
    if not audit["complete"]:
        raise SystemExit(json.dumps(audit, indent=2))
    seed_rows, aggregate_rows = aggregate_convergence(runs)
    write_csv(args.output / "convergence_by_seed.csv", seed_rows)
    write_csv(args.output / "aggregated_convergence.csv", aggregate_rows)
    plot_convergence(aggregate_rows, args.output / "figures")
    metric_rows, verification = verify_predictive_metrics(runs, args.central_root)
    write_csv(args.output / "predictive_metrics_by_run.csv", metric_rows)
    write_supporting_definitions(args.output, audit, verification)
    write_alpha_feasibility(args.output)
    manifest = {"source_formal_root": str(args.formal_root), "source_central_root": str(args.central_root), "output": str(args.output), "scenarios": SCENARIOS, "seeds": SEEDS, "aggregation": "mean with observed min-max bands across seeds; no interpolation or smoothing", "files": ["convergence_by_seed.csv", "aggregated_convergence.csv", "predictive_metrics_by_run.csv", "record_audit.json", "predictive_metrics_verification.json", "resource_cost_definitions.md", "alpha_sensitivity_feasibility.md"]}
    (args.output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"formal_runs_verified": len(runs), "all_per_update_trajectories_complete": audit["complete"], "figures": 6, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
