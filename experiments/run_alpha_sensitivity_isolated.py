"""Run one alpha-sensitivity experiment using an isolated ServerApp copy.

The repository's presentation-ready Flower implementation is not edited. A
temporary copy of server_app.py is loaded with the smallest configuration-only
change: FLOWER_BASE_COEFFICIENT is read when no Flower run-config value exists,
and the effective value is recorded in the configuration event and manifest.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from flwr.simulation import run_simulation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.flower_async.client_app import client_app  # noqa: E402
from src.flower_async.scenarios import build_scenario  # noqa: E402


def load_isolated_server() -> tuple[object, Path]:
    source_path = PROJECT_ROOT / "src" / "flower_async" / "server_app.py"
    source = source_path.read_text(encoding="utf-8")
    source = source.replace(
        'aggregator = FlowerAsyncAggregator(model, base_coefficient=float(config.get("base_coefficient", 0.5)))',
        'base_coefficient = float(config.get("base_coefficient", os.environ.get("FLOWER_BASE_COEFFICIENT", 0.5)))\n'
        '    aggregator = FlowerAsyncAggregator(model, base_coefficient=base_coefficient)',
    )
    source = source.replace(
        'log({"event": "experiment_configuration", "profile": scenario_profile, "estimated_model_bytes": model_bytes, "evaluate_test": evaluate_test})',
        'log({"event": "experiment_configuration", "profile": scenario_profile, "estimated_model_bytes": model_bytes, "evaluate_test": evaluate_test, "base_coefficient": base_coefficient})',
    )
    source = source.replace(
        '"evaluate_test": evaluate_test, "base_coefficient": float(config.get("base_coefficient", 0.5)),',
        '"evaluate_test": evaluate_test, "base_coefficient": base_coefficient,',
    )
    if "FLOWER_BASE_COEFFICIENT" not in source or "base_coefficient = float(config.get" not in source:
        raise RuntimeError("Isolated ServerApp patch did not apply")
    temp_dir = Path(tempfile.mkdtemp(prefix="alpha_server_app_"))
    module_path = temp_dir / "server_app.py"
    module_path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("alpha_isolated_server_app", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load isolated ServerApp module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.server_app, temp_dir


def verify_run(output_dir: Path, alpha: float) -> dict:
    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if abs(float(manifest.get("base_coefficient")) - alpha) > 1e-12:
        raise RuntimeError(f"Manifest alpha mismatch: {manifest.get('base_coefficient')} != {alpha}")
    accepted = []
    for line in (output_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") == "update_accepted":
            accepted.append(event)
    mismatches = []
    for event in accepted:
        expected = alpha / (1.0 + int(event["staleness"]))
        if abs(float(event["aggregation_weight"]) - expected) > 1e-12:
            mismatches.append({"update_id": event.get("update_id"), "observed": event.get("aggregation_weight"), "expected": expected})
    if mismatches:
        raise RuntimeError(json.dumps({"weight_mismatches": mismatches}, indent=2))
    return {"alpha": alpha, "status": manifest.get("status"), "accepted_updates": len(accepted), "manifest_alpha": manifest.get("base_coefficient"), "weight_mismatches": 0, "output_directory": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("D",), default="D")
    parser.add_argument("--alpha", "--base-coefficient", dest="alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--partition-seed", type=int, default=2026)
    parser.add_argument("--output-root", type=Path, default=Path("results/alpha_sensitivity_D"))
    parser.add_argument("--max-updates-per-client", type=int, default=10)
    parser.add_argument("--run-duration", type=float, default=60.0)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--with-test-evaluation", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.alpha <= 1.0:
        parser.error("--alpha must satisfy 0 < alpha <= 1")
    if args.max_updates_per_client < 1 or args.run_duration <= 0 or args.local_epochs < 1:
        parser.error("update, duration and epoch values must be positive")
    output_dir = args.output_root / f"alpha_{args.alpha:g}" / f"scenario_{args.scenario}_seed_{args.seed}"
    if output_dir.exists():
        parser.error(f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    scenario_path = output_dir / "scenario.json"
    scenario_path.write_text(json.dumps(build_scenario(args.scenario, args.seed), indent=2) + "\n", encoding="utf-8")
    control_path = output_dir / "control.json"
    control_path.write_text(json.dumps({"clients": {f"client_{i}": "connected" for i in range(3)}}, indent=2) + "\n", encoding="utf-8")
    os.environ.update({
        "PYTHONPATH": str(PROJECT_ROOT), "FLOWER_OUTPUT": str(output_dir / "events.jsonl"),
        "FLOWER_CONTROL": str(control_path), "FLOWER_SCENARIO": str(scenario_path),
        "FLOWER_STATUS": str(output_dir / "run_status.json"), "FLOWER_MANIFEST": str(output_dir / "run_manifest.json"),
        "FLOWER_CHECKPOINT": str(output_dir / "global_model_final.pt"), "FLOWER_SEED": str(args.seed),
        "FLOWER_PARTITION_SEED": str(args.partition_seed), "FLOWER_MAX_UPDATES": str(args.max_updates_per_client),
        "FLOWER_RUN_DURATION": str(args.run_duration), "FLOWER_LOCAL_EPOCHS": str(args.local_epochs),
        "FLOWER_EVALUATE_TEST": "1" if args.with_test_evaluation else "0", "FLOWER_BASE_COEFFICIENT": str(args.alpha),
    })
    isolated_server, temp_dir = load_isolated_server()
    try:
        run_simulation(
            server_app=isolated_server,
            client_app=client_app,
            num_supernodes=3,
            backend_name="ray",
            backend_config={"init_args": {"num_cpus": 4, "include_dashboard": False}, "client_resources": {"num_cpus": 1}},
            verbose_logging=False,
        )
        print(json.dumps(verify_run(output_dir, args.alpha), indent=2))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
