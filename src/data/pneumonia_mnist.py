"""Reproducible PneumoniaMNIST loading and client partitioning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class DatasetPartitions:
    """Indices for non-overlapping simulated clients."""

    client_indices: Dict[str, np.ndarray]
    class_counts: Dict[str, Dict[int, int]]


def partition_indices_stratified(
    labels: np.ndarray,
    client_ids: Tuple[str, ...] = ("client_0", "client_1", "client_2"),
    seed: int = 2026,
) -> DatasetPartitions:
    """Split labels into deterministic, approximately balanced stratified clients.

    Samples from each class are shuffled with a local RNG and assigned round-robin.
    This preserves similar class proportions without introducing artificial
    heterogeneity as an experimental variable.
    """

    labels = np.asarray(labels).reshape(-1)
    if labels.size == 0:
        raise ValueError("labels must not be empty")
    if len(client_ids) < 2 or len(set(client_ids)) != len(client_ids):
        raise ValueError("client_ids must contain at least two unique IDs")

    rng = np.random.default_rng(seed)
    assignments = {client_id: [] for client_id in client_ids}
    for label in np.unique(labels):
        class_indices = np.flatnonzero(labels == label)
        shuffled = rng.permutation(class_indices)
        for offset, index in enumerate(shuffled):
            client_id = client_ids[offset % len(client_ids)]
            assignments[client_id].append(int(index))

    client_indices = {
        client_id: np.asarray(sorted(indices), dtype=np.int64)
        for client_id, indices in assignments.items()
    }
    class_counts = {
        client_id: {
            int(label): int(np.sum(labels[indices] == label))
            for label in np.unique(labels)
        }
        for client_id, indices in client_indices.items()
    }
    return DatasetPartitions(client_indices=client_indices, class_counts=class_counts)


def load_pneumonia_mnist(
    root: str | Path = "data/medmnist",
    download: bool = True,
):
    """Load official train/validation/test PneumoniaMNIST datasets.

    Images are converted to one-channel tensors and normalised using a fixed
    0.5 mean and standard deviation so preprocessing is identical everywhere.
    """

    try:
        from medmnist import PneumoniaMNIST
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError(
            "PneumoniaMNIST requires medmnist and torchvision; install project requirements first"
        ) from exc

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=(0.5,), std=(0.5,))]
    )
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    datasets = {
        split: PneumoniaMNIST(root=str(root_path), split=split, transform=transform, download=download)
        for split in ("train", "val", "test")
    }
    return datasets
