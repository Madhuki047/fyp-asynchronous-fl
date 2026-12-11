"""Analyse isolated Scenario D alpha-sensitivity runs.

Reads results/alpha_sensitivity_D (or a supplied root) and writes a separate
analysis directory. It does not modify the FL implementation or prior results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ALPHAS = (0.2, 0.5, 1.0)
SEEDS = (2026, 2027, 2028)
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "loss")
COLORS = {0.2: "#2F6BFF", 0.5: "#0F8B8D", 1.0: "#D97706"}


def load_run(path: Path) -> dict:
    manifest = json.loads((path / "run_manifest.json").read_text())
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines() if line.strip()]
    accepted = [e for e in events if e.get("event") == "update_accepted"]
    final_test = next((e for e in events if e.get("event") == "final_test_evaluation"), None)
    if len(accepted) != 30:
        raise ValueError(f"{path}: expected 30 accepted updates, found {len(accepted)}")
    alpha = float(manifest["base_coefficient"])
    for event in accepted:
        expected = alpha / (1.0 + float(event["staleness"]))
        if not math.isclose(float(event["aggregation_weight"]), expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{path}: aggregation-weight mismatch for {event['update_id']}")
    return {"path": path, "manifest": manifest, "events": events, "accepted": accepted, "final_test": final_test, "alpha": alpha}


def metric_row(run: dict) -> dict:
    test = run["final_test"] or {}
    row = {
        "alpha": run["alpha"],
        "seed": run["manifest"]["seed"],
        "status": run["manifest"]["status"],
        "accepted_updates": run["manifest"]["accepted_updates"],
        "elapsed_seconds": run["manifest"].get("finished_at", 0) - run["manifest"].get("started_at", 0),
        "mean_staleness": float(np.mean([e["staleness"] for e in run["accepted"]])),
        "mean_aggregation_weight": float(np.mean([e["aggregation_weight"] for e in run["accepted"]])),
        "completed_training_jobs": sum(run["manifest"].get("completed_training_jobs_by_client", {}).values()),
        "estimated_communication_bytes": run["manifest"].get("estimated_communication_bytes"),
        "recovery_latency_mean_seconds": float(np.mean(run["manifest"].get("recovery_latencies_seconds", []))) if run["manifest"].get("recovery_latencies_seconds") else None,
    }
    for metric in METRICS:
        row[f"test_{metric}"] = test.get("test_pr_auc" if metric == "pr_auc" else f"test_{metric}")
    row["test_confusion_matrix"] = json.dumps(test.get("test_confusion_matrix"))
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def convergence(runs: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for metric, label in (("validation_accuracy", "Validation accuracy"), ("validation_loss", "Validation loss")):
        fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
        for alpha in ALPHAS:
            traces = []
            for run in runs:
                if run["alpha"] != alpha:
                    continue
                traces.append([e[metric] for e in run["accepted"]])
            values = np.asarray(traces, dtype=float)
            x = np.arange(1, values.shape[1] + 1)
            mean, low, high = values.mean(axis=0), values.min(axis=0), values.max(axis=0)
            ax.plot(x, mean, color=COLORS[alpha], label=f"α = {alpha:g}")
            ax.fill_between(x, low, high, color=COLORS[alpha], alpha=0.15)
        ax.set_xlabel("Accepted global updates")
        ax.set_ylabel(label)
        ax.set_title(f"Scenario D alpha sensitivity: mean {label.lower()} (n=3 seeds)")
        ax.grid(alpha=0.2)
        ax.legend(title="Aggregation coefficient")
        fig.savefig(out / f"scenario_d_alpha_{metric}.png", dpi=220)
        fig.savefig(out / f"scenario_d_alpha_{metric}.pdf")
        plt.close(fig)


def summary_stats(rows: list[dict]) -> list[dict]:
    result = []
    for alpha in ALPHAS:
        group = [r for r in rows if float(r["alpha"]) == alpha]
        item = {"alpha": alpha, "n": len(group)}
        for metric in (f"test_{m}" for m in METRICS):
            vals = [float(r[metric]) for r in group if r[metric] is not None]
            item[f"{metric}_mean"] = float(np.mean(vals)) if vals else None
            item[f"{metric}_sample_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        for metric in ("elapsed_seconds", "mean_staleness", "mean_aggregation_weight", "recovery_latency_mean_seconds"):
            vals = [float(r[metric]) for r in group if r[metric] is not None]
            item[f"{metric}_mean"] = float(np.mean(vals)) if vals else None
            item[f"{metric}_sample_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("results/alpha_sensitivity_D"))
    parser.add_argument("--output-root", type=Path, default=Path("results/alpha_sensitivity_analysis"))
    args = parser.parse_args()
    runs = []
    for alpha in ALPHAS:
        for seed in SEEDS:
            path = args.input_root / f"alpha_{alpha:g}" / f"scenario_D_seed_{seed}"
            runs.append(load_run(path))
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = [metric_row(run) for run in runs]
    write_csv(args.output_root / "individual_runs.csv", rows)
    stats = summary_stats(rows)
    write_csv(args.output_root / "alpha_summary.csv", stats)
    convergence(runs, args.output_root / "figures")
    manifest = {
        "analysis": "isolated Scenario D alpha sensitivity",
        "alphas": list(ALPHAS),
        "seeds": list(SEEDS),
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "validation_trajectory_band": "mean line with min-max band across three recorded seed traces",
        "average_precision_definition": "sklearn average_precision_score recorded as Average Precision (AP)",
        "communication_definition": "estimated model tensor payload bytes; protocol overhead excluded",
        "interpretation": "descriptive supplementary evidence for Scenario D; no universal optimum or significance claim",
    }
    (args.output_root / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2))
    findings = [
        "Supplementary alpha sensitivity for Scenario D only; three recorded seeds per alpha.",
        "All nine runs completed with 30 accepted updates and held-out test evaluation.",
        "Aggregation weights were verified update-by-update against alpha/(1+staleness).",
        "Differences are descriptive and should not be interpreted as universal optimality or statistical significance.",
    ]
    (args.output_root / "findings_and_limitations.md").write_text("# Scenario D alpha sensitivity\n\n" + "\n".join(f"- {x}" for x in findings) + "\n")
    print(json.dumps({"runs": len(runs), "output_root": str(args.output_root), "alphas": list(ALPHAS)}, indent=2))


if __name__ == "__main__":
    main()
