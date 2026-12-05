"""Small normal-connectivity Stage 2 integration experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Subset

from src.clients import AsyncClient
from src.data import load_pneumonia_mnist, partition_indices_stratified
from src.models import PneumoniaCNN
from src.server import AsyncAggregationServer
from src.simulation import EventScheduler
from src.training import seed_everything


def _small_balanced_subset(dataset, labels: np.ndarray, indices: np.ndarray, per_class: int = 32) -> Subset:
    selected = np.concatenate([indices[labels[indices] == label][:per_class] for label in (0, 1)])
    return Subset(dataset, selected.tolist())


def run_normal_experiment(output_dir: str | Path = "results/stage2_normal") -> list[dict]:
    seed = 2026
    seed_everything(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    datasets = load_pneumonia_mnist("data/medmnist", download=False)
    labels = np.asarray(datasets["train"].labels).reshape(-1)
    partitions = partition_indices_stratified(labels, seed=seed)
    model = PneumoniaCNN()
    server = AsyncAggregationServer(model, base_coefficient=0.5)
    scheduler = EventScheduler()
    clients = []
    durations = {"client_0": 1.0, "client_1": 3.0, "client_2": 5.0}
    for position, client_id in enumerate(partitions.client_indices):
        subset = _small_balanced_subset(datasets["train"], labels, partitions.client_indices[client_id])
        client = AsyncClient(
            client_id,
            subset,
            server,
            scheduler,
            computation_duration=durations[client_id],
            communication_delay=1.0,
            local_epochs=1,
            batch_size=16,
            learning_rate=0.001,
            seed=seed + position,
            max_updates=2,
        )
        client.register_handlers()
        client.start()
        clients.append(client)

    scheduler.run()
    records = list(scheduler.event_log)
    with (output_path / "events.json").open("w") as file:
        json.dump(records, file, indent=2)
    fieldnames = sorted({key for record in records for key in record})
    with (output_path / "events.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "scenario": "A_normal_connectivity",
        "seed": seed,
        "final_simulated_time": scheduler.current_time,
        "final_model_version": server.version,
        "accepted_updates": sum(result.accepted for result in server.history),
        "arrival_order": [result.update_id for result in server.history if result.accepted],
        "staleness": [result.staleness for result in server.history if result.accepted],
        "client_sample_counts": {client.client_id: len(client.train_dataset) for client in clients},
        "class_distribution": partitions.class_counts,
    }
    with (output_path / "summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))
    return records


if __name__ == "__main__":
    run_normal_experiment()
