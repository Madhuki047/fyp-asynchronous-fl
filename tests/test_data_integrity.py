"""Integrity and reproducibility tests for the first implementation milestone."""

from pathlib import Path

import numpy as np
from src.data.pneumonia_mnist import load_pneumonia_mnist, partition_indices_stratified


def test_stratified_partition_is_complete_disjoint_and_reproducible():
    labels = np.array([0] * 12 + [1] * 9)
    first = partition_indices_stratified(labels, seed=7)
    second = partition_indices_stratified(labels, seed=7)

    first_sets = list(first.client_indices.values())
    assert np.array_equal(np.sort(np.concatenate(first_sets)), np.arange(labels.size))
    for index, left in enumerate(first_sets):
        for right in first_sets[index + 1 :]:
            assert len(np.intersect1d(left, right)) == 0
    for client_id in first.client_indices:
        assert np.array_equal(first.client_indices[client_id], second.client_indices[client_id])
        assert first.class_counts[client_id] == second.class_counts[client_id]


DATA_ROOT = Path("data/medmnist")


def test_pneumonia_mnist_official_splits_are_separate():
    datasets = load_pneumonia_mnist(root=DATA_ROOT, download=False)
    assert set(datasets) == {"train", "val", "test"}
    assert [len(datasets[name]) for name in ("train", "val", "test")] == [4708, 524, 624]
    assert datasets["train"].imgs.shape[1:] == (28, 28)
    assert np.asarray(datasets["train"].labels).reshape(-1).min() >= 0
    assert np.asarray(datasets["train"].labels).reshape(-1).max() <= 1
    assert not np.shares_memory(datasets["train"].imgs, datasets["val"].imgs)
    assert not np.shares_memory(datasets["train"].imgs, datasets["test"].imgs)


def test_three_client_partition_covers_only_training_samples():
    datasets = load_pneumonia_mnist(root=DATA_ROOT, download=False)
    labels = np.asarray(datasets["train"].labels).reshape(-1)
    partitions = partition_indices_stratified(labels, seed=2026)
    all_indices = np.concatenate(list(partitions.client_indices.values()))
    assert len(all_indices) == len(np.unique(all_indices)) == len(labels)
    assert set(all_indices) == set(range(len(labels)))
    assert int(all_indices.min()) >= 0
    assert int(all_indices.max()) < len(datasets["train"])

