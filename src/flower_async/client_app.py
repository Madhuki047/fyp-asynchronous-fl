"""Flower ClientApp for one local PneumoniaMNIST training job per message."""

from __future__ import annotations

import time

from flwr.clientapp import ClientApp
from flwr.common import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from torch.utils.data import Subset

from src.data.pneumonia_mnist import load_pneumonia_mnist, partition_indices_stratified
from src.models import PneumoniaCNN
from src.training.local import train_local_model


client_app = ClientApp()


@client_app.train()
def train(message: Message, context) -> Message:
    started = time.perf_counter()
    config = message.content["config"]
    client_id = str(config["client_id"])
    client_index = int(config["client_index"])
    seed = int(config["seed"])
    partition_seed = int(config.get("partition_seed", 2026))
    datasets = load_pneumonia_mnist(root=str(config["data_root"]), download=False)
    partitions = partition_indices_stratified(
        datasets["train"].labels,
        client_ids=("client_0", "client_1", "client_2"),
        seed=partition_seed,
    )
    indices = partitions.client_indices[f"client_{client_index}"]
    model = PneumoniaCNN()
    model.load_state_dict(message.content["arrays"].to_torch_state_dict())
    losses = train_local_model(
        model,
        Subset(datasets["train"], indices.tolist()),
        epochs=int(config["local_epochs"]),
        batch_size=int(config["batch_size"]),
        learning_rate=float(config["learning_rate"]),
        seed=seed + client_index,
        device="cpu",
    )
    update_id = str(config["update_id"])
    duration = time.perf_counter() - started
    return Message(
        content=RecordDict(
            {
                "arrays": ArrayRecord(torch_state_dict=model.state_dict()),
                "metrics": MetricRecord(
                    {
                        "base_version": int(config["base_version"]),
                        "num_examples": len(indices),
                        "train_loss": float(losses[-1]),
                        "computation_seconds": float(duration),
                    }
                ),
                "config": ConfigRecord({"client_id": client_id, "update_id": update_id}),
            }
        ),
        reply_to=message,
    )
