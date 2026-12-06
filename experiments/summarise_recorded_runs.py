"""Create reproducible summaries from existing centralised and FL artefacts.

This script is read-only with respect to source and existing results. Outputs
are written to a caller-selected new directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.recorded_runs import (
    equal_time_snapshots,
    equal_update_snapshots,
    load_automated_runs,
    load_centralised_runs,
    summarise_async_run,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--automated-root", type=Path, default=Path("results/automated"))
    parser.add_argument("--centralised-root", type=Path, default=Path("results/centralised"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--equal-updates", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--equal-times", type=float, nargs="+", default=[10.0, 20.0, 30.0])
    args = parser.parse_args()

    async_runs = load_automated_runs(args.automated_root)
    centralised_runs = load_centralised_runs(args.centralised_root)
    summaries = [summarise_async_run(run) for run in async_runs]
    equal_time = equal_time_snapshots(async_runs, args.equal_times)
    equal_updates = equal_update_snapshots(async_runs, args.equal_updates)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "asynchronous_run_summary.csv", summaries)
    write_csv(args.output_dir / "equal_elapsed_time_snapshots.csv", equal_time)
    write_csv(args.output_dir / "equal_accepted_update_snapshots.csv", equal_updates)
    (args.output_dir / "centralised_runs.json").write_text(json.dumps(centralised_runs, indent=2), encoding="utf-8")
    (args.output_dir / "methodology.json").write_text(json.dumps({
        "equal_time_rule": "last recorded accepted update at or before each requested elapsed time; no interpolation",
        "equal_update_rule": "eligible only when every included run reaches the requested accepted-update count",
        "source_artefacts": [str(args.automated_root), str(args.centralised_root)],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote evaluation summary to {args.output_dir}")


if __name__ == "__main__":
    main()

