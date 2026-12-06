"""Run one isolated, automated asynchronous Flower scenario.

The pilot runner uses validation-only evaluation. Final held-out test evaluation
is intentionally opt-in for the formal completed study.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from flwr.simulation import run_simulation

from src.flower_async.client_app import client_app
from src.flower_async.scenarios import build_scenario
from src.flower_async.server_app import server_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("A", "B", "C", "D"), required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--partition-seed", type=int, default=2026)
    parser.add_argument("--output-root", type=Path, default=Path("results/automated"))
    parser.add_argument("--max-updates-per-client", type=int, default=10)
    parser.add_argument("--run-duration", type=float, default=60.0)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--base-coefficient", type=float, default=0.5)
    parser.add_argument("--with-test-evaluation", action="store_true")
    args = parser.parse_args()

    if args.max_updates_per_client < 1 or args.run_duration <= 0 or args.local_epochs < 1:
        parser.error("update, duration and epoch values must be positive")
    if not 0.0 < args.base_coefficient <= 1.0:
        parser.error("--base-coefficient must satisfy 0 < alpha <= 1")

    output_dir = args.output_root / f"scenario_{args.scenario}_seed_{args.seed}"
    if output_dir.exists():
        parser.error(f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)

    profile = build_scenario(args.scenario, args.seed)
    scenario_path = output_dir / "scenario.json"
    scenario_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    control_path = output_dir / "control.json"
    control_path.write_text(json.dumps({"clients": {f"client_{i}": "connected" for i in range(3)}}, indent=2) + "\n", encoding="utf-8")

    environment = {
        "PYTHONPATH": str(PROJECT_ROOT),
        "FLOWER_OUTPUT": str(output_dir / "events.jsonl"),
        "FLOWER_CONTROL": str(control_path),
        "FLOWER_SCENARIO": str(scenario_path),
        "FLOWER_STATUS": str(output_dir / "run_status.json"),
        "FLOWER_MANIFEST": str(output_dir / "run_manifest.json"),
        "FLOWER_CHECKPOINT": str(output_dir / "global_model_final.pt"),
        "FLOWER_SEED": str(args.seed),
        "FLOWER_PARTITION_SEED": str(args.partition_seed),
        "FLOWER_MAX_UPDATES": str(args.max_updates_per_client),
        "FLOWER_RUN_DURATION": str(args.run_duration),
        "FLOWER_LOCAL_EPOCHS": str(args.local_epochs),
        "FLOWER_EVALUATE_TEST": "1" if args.with_test_evaluation else "0",
    }
    os.environ.update(environment)

    print(f"Running scenario {args.scenario} with seed {args.seed}")
    print(f"Output directory: {output_dir}")
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=3,
        backend_name="ray",
        backend_config={
            "init_args": {"num_cpus": 4, "include_dashboard": False},
            "client_resources": {"num_cpus": 1},
        },
        verbose_logging=False,
    )

    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(json.dumps({
            "scenario": args.scenario,
            "status": manifest.get("status"),
            "accepted_updates": manifest.get("accepted_updates"),
            "accepted_updates_by_client": manifest.get("accepted_updates_by_client"),
            "buffered_updates": manifest.get("buffered_updates"),
            "output_directory": str(output_dir),
        }, indent=2))


if __name__ == "__main__":
    main()
