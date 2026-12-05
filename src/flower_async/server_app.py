"""Flower ServerApp with independent polling and dashboard control hooks."""

from __future__ import annotations

import json
import os
import platform
import time
from importlib.metadata import version as package_version
from pathlib import Path

import torch
from flwr.common import ArrayRecord, ConfigRecord, Message, RecordDict
from flwr.serverapp import ServerApp
from torch.utils.data import DataLoader

from src.data.pneumonia_mnist import load_pneumonia_mnist, partition_indices_stratified
from src.flower_async.aggregation import FlowerAsyncAggregator
from src.models import PneumoniaCNN
from src.training.local import evaluate_model, seed_everything


server_app = ServerApp()
_RUN_STARTED = time.monotonic()


def _log(path: Path, event: dict) -> None:
    event.setdefault("elapsed_seconds", time.monotonic() - _RUN_STARTED)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _evaluation_fields(metrics: dict[str, object], prefix: str = "validation") -> dict[str, object]:
    return {
        f"{prefix}_loss": float(metrics["loss"]),
        f"{prefix}_accuracy": float(metrics["accuracy"]),
        f"{prefix}_precision": float(metrics["precision"]),
        f"{prefix}_recall": float(metrics["recall"]),
        f"{prefix}_f1": float(metrics["f1"]),
        f"{prefix}_roc_auc": float(metrics["roc_auc"]),
        f"{prefix}_pr_auc": float(metrics["pr_auc"]),
        f"{prefix}_confusion_matrix": metrics["confusion_matrix"],
        f"{prefix}_prediction_distribution": metrics["prediction_distribution"],
    }


def _read_control(path: Path, clients: list[str]) -> dict[str, str]:
    defaults = {client_id: "connected" for client_id in clients}
    if not path.exists():
        return defaults
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        requested = payload.get("clients", payload)
    except (OSError, json.JSONDecodeError):
        return defaults
    return {
        client_id: requested.get(client_id, "connected")
        if requested.get(client_id, "connected") in {"connected", "delayed", "disconnected"}
        else "connected"
        for client_id in clients
    }


def _process_reply(output, model, validation_loader, aggregator, reply, client_id, recovery_started):
    metrics = reply.content["metrics"]
    reply_config = reply.content["config"]
    update_id = str(reply_config["update_id"])
    result = aggregator.apply(
        update_id=update_id,
        base_version=int(metrics["base_version"]),
        parameters=reply.content["arrays"].to_torch_state_dict(),
    )
    validation_metrics = None
    if result.accepted:
        model.load_state_dict(aggregator.parameters)
        validation_metrics = evaluate_model(model, validation_loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    event = {
        "event": "update_accepted" if result.accepted else "update_rejected",
        "client_id": client_id,
        "update_id": update_id,
        "server_version_before": result.version_before,
        "server_version_after": result.version_after,
        "staleness": result.staleness,
        "aggregation_weight": result.weight,
        "client_base_version": int(metrics["base_version"]),
        "train_loss": float(metrics["train_loss"]),
        "computation_seconds": float(metrics["computation_seconds"]),
    }
    if validation_metrics is not None:
        event.update(_evaluation_fields(validation_metrics))
    if result.accepted and client_id in recovery_started:
        event["reconnection_to_first_accepted_update_seconds"] = time.monotonic() - recovery_started.pop(client_id)
        _log(output, {"event": "recovery_completed", "client_id": client_id, "update_id": update_id, "reconnection_to_first_accepted_update_seconds": event["reconnection_to_first_accepted_update_seconds"]})
    _log(output, event)
    return result.accepted


@server_app.main()
def main(grid, context) -> None:
    config = context.run_config
    output = Path(str(config.get("output", os.environ.get("FLOWER_OUTPUT", "results/flower_normal/events.jsonl"))))
    control_path = Path(str(config.get("control_path", os.environ.get("FLOWER_CONTROL", "results/flower_normal/control.json"))))
    data_root = str(config.get("data_root", "data/medmnist"))
    seed = int(config.get("seed", os.environ.get("FLOWER_SEED", 2026)))
    max_updates = int(config.get("max_updates", os.environ.get("FLOWER_MAX_UPDATES", 1)))
    run_duration = float(config.get("run_duration", os.environ.get("FLOWER_RUN_DURATION", 300.0)))
    communication_delay = float(config.get("communication_delay", os.environ.get("FLOWER_COMMUNICATION_DELAY", 0.0)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    checkpoint_path = Path(str(config.get("checkpoint_path", os.environ.get("FLOWER_CHECKPOINT", output.parent / "global_model_final.pt"))))
    manifest_path = Path(str(config.get("manifest_path", os.environ.get("FLOWER_MANIFEST", output.parent / "run_manifest.json"))))
    status_path = Path(str(config.get("status_path", os.environ.get("FLOWER_STATUS", output.parent / "run_status.json"))))
    run_started_at = time.time()
    local_epochs = int(config.get("local_epochs", os.environ.get("FLOWER_LOCAL_EPOCHS", 1)))
    batch_size = int(config.get("batch_size", 32))
    learning_rate = float(config.get("learning_rate", 1e-3))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(status_path, {"status": "running", "started_at": run_started_at})

    nodes = []
    deadline = time.monotonic() + 30.0
    while not nodes and time.monotonic() < deadline:
        nodes = sorted(grid.get_node_ids())
        if not nodes:
            time.sleep(0.1)

    client_ids = [f"client_{i}" for i in range(min(3, len(nodes)))]
    node_by_client = dict(zip(client_ids, nodes))
    states = _read_control(control_path, client_ids)
    last_states = dict(states)
    recovery_started: dict[str, float] = {}
    buffered: dict[str, tuple[object, str]] = {}
    pending: set[str] = set()
    inflight_clients: set[str] = set()
    requests: dict[str, Message] = {}
    next_number = {client_id: 0 for client_id in client_ids}
    accepted_by_client = {client_id: 0 for client_id in client_ids}
    accepted_count = 0

    seed_everything(seed)
    model = PneumoniaCNN()
    aggregator = FlowerAsyncAggregator(model, base_coefficient=float(config.get("base_coefficient", 0.5)))
    datasets = load_pneumonia_mnist(root=data_root, download=False)
    validation = datasets["val"]
    validation_loader = DataLoader(validation, batch_size=128, shuffle=False)
    initial = evaluate_model(model, validation_loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    _log(output, {"event": "global_validation", "server_version": 0, **_evaluation_fields(initial)})

    def make_request(client_id: str) -> str:
        client_index = int(client_id.rsplit("_", 1)[1])
        update_id = f"{client_id}:update:{next_number[client_id]}"
        next_number[client_id] += 1
        requests[update_id] = Message(
            content=RecordDict(
                {
                    "arrays": ArrayRecord(torch_state_dict=aggregator.parameters),
                    "config": ConfigRecord(
                        {
                            "client_id": client_id,
                            "client_index": client_index,
                            "update_id": update_id,
                            "base_version": aggregator.version,
                            "seed": seed,
                            "data_root": data_root,
                            "local_epochs": local_epochs,
                            "batch_size": batch_size,
                            "learning_rate": learning_rate,
                        }
                    ),
                }
            ),
            dst_node_id=node_by_client[client_id],
            message_type="train",
            ttl=3600.0,
            group_id=update_id,
        )
        _log(output, {"event": "model_download_requested", "client_id": client_id, "client_base_version": aggregator.version, "node_id": node_by_client[client_id], "state": states[client_id]})
        return update_id

    def send(update_ids: list[str]) -> None:
        for update_id in update_ids:
            client_id = str(requests[update_id].content["config"]["client_id"])
            delay = communication_delay * (2.0 if states[client_id] == "delayed" else 1.0)
            if delay > 0:
                _log(output, {"event": "communication_delay", "client_id": client_id, "update_id": update_id, "communication_delay_seconds": delay})
                time.sleep(delay)
            message_ids = list(grid.push_messages([requests[update_id]]))
            pending.update(message_ids)
            inflight_clients.add(client_id)

    initial_ids = [make_request(client_id) for client_id in client_ids if states[client_id] != "disconnected"]
    send(initial_ids)
    started = time.monotonic()
    while (time.monotonic() - started < run_duration) or pending or buffered:
        states = _read_control(control_path, client_ids)
        for client_id, state in states.items():
            if state != last_states[client_id]:
                if state == "connected" and last_states[client_id] == "disconnected":
                    recovery_started[client_id] = time.monotonic()
                _log(output, {"event": "connectivity_changed", "client_id": client_id, "connectivity_state": state})
                last_states[client_id] = state
                if state == "connected" and client_id not in inflight_clients and not any(item[1] == client_id for item in buffered.values()) and accepted_by_client[client_id] < max_updates:
                    send([make_request(client_id)])

        replies = list(grid.pull_messages(reply_to_message_ids=list(pending))) if pending else []
        for reply in replies:
            pending.discard(reply.metadata.reply_to_message_id)
            reply_config = reply.content["config"]
            update_id = str(reply_config["update_id"])
            client_id = str(reply_config["client_id"])
            inflight_clients.discard(client_id)
            if states[client_id] == "disconnected":
                buffered[update_id] = (reply, client_id)
                _log(output, {"event": "update_buffered", "client_id": client_id, "update_id": update_id, "client_base_version": int(reply.content["metrics"]["base_version"])})
            else:
                accepted = _process_reply(output, model, validation_loader, aggregator, reply, client_id, recovery_started)
                accepted_count += int(accepted)
                accepted_by_client[client_id] += int(accepted)
                if accepted_by_client[client_id] < max_updates and states[client_id] != "disconnected":
                    send([make_request(client_id)])

        for update_id, (reply, client_id) in list(buffered.items()):
            if states[client_id] != "disconnected":
                buffered.pop(update_id)
                accepted = _process_reply(output, model, validation_loader, aggregator, reply, client_id, recovery_started)
                accepted_count += int(accepted)
                accepted_by_client[client_id] += int(accepted)
                if accepted_by_client[client_id] < max_updates:
                    send([make_request(client_id)])
        if accepted_count >= max_updates * len(client_ids) and not pending and not buffered:
            break
        time.sleep(0.05)

    termination_reason = "completed" if accepted_count >= max_updates * len(client_ids) and not pending and not buffered else "time_budget_expired"
    final_test = evaluate_model(model, DataLoader(datasets["test"], batch_size=128, shuffle=False), torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "architecture": "PneumoniaCNN",
        "global_version": aggregator.version,
        "seed": seed,
        "training": {"local_epochs": local_epochs, "batch_size": batch_size, "learning_rate": learning_rate, "device": "cpu"},
        "dataset_sizes": {name: len(dataset) for name, dataset in datasets.items()},
        "test_metrics": final_test,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    _log(output, {"event": "final_test_evaluation", "server_version": aggregator.version, **_evaluation_fields(final_test, prefix="test")})
    train_partitions = partition_indices_stratified(datasets["train"].labels, seed=seed)
    manifest = {
        "status": termination_reason,
        "started_at": run_started_at,
        "finished_at": time.time(),
        "seed": seed,
        "max_updates_per_client": max_updates,
        "run_duration_seconds": run_duration,
        "communication_delay_seconds": communication_delay,
        "base_coefficient": float(config.get("base_coefficient", 0.5)),
        "training": {"local_epochs": local_epochs, "batch_size": batch_size, "learning_rate": learning_rate, "device": "cpu"},
        "dataset_sizes": {name: len(dataset) for name, dataset in datasets.items()},
        "client_partition_sizes": {client_id: len(indices) for client_id, indices in train_partitions.client_indices.items()},
        "client_class_counts": train_partitions.class_counts,
        "global_version": aggregator.version,
        "accepted_updates": accepted_count,
        "checkpoint_path": str(checkpoint_path),
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "flower": package_version("flwr"), "ray": package_version("ray")},
        "asynchronous_order_is_runtime_observed": True,
    }
    _write_json(manifest_path, manifest)
    _write_json(status_path, {"status": termination_reason, "finished_at": manifest["finished_at"], "global_version": aggregator.version, "accepted_updates": accepted_count})
