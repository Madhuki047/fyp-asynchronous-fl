"""Deterministic, CPU-first local training utilities."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class TrainingResult:
    losses: List[float]
    validation: Dict[str, object]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for repeatable CPU experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _labels_to_tensor(labels: torch.Tensor | np.ndarray) -> torch.Tensor:
    return torch.as_tensor(labels, dtype=torch.long).reshape(-1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train for one local epoch and return mean cross-entropy loss."""

    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = _labels_to_tensor(labels).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        batch_size = labels.shape[0]
        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
    if total_samples == 0:
        raise ValueError("training loader is empty")
    return total_loss / total_samples


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate classification metrics and a binary confusion matrix."""

    model.eval()
    losses: List[float] = []
    true_labels: List[int] = []
    predicted_labels: List[int] = []
    positive_scores: List[float] = []
    for images, labels in loader:
        images = images.to(device)
        labels = _labels_to_tensor(labels).to(device)
        logits = model(images)
        losses.append(float(criterion(logits, labels)) * labels.shape[0])
        probabilities = torch.softmax(logits, dim=1)[:, 1]
        true_labels.extend(labels.cpu().tolist())
        predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())
        positive_scores.extend(probabilities.cpu().tolist())

    if not true_labels:
        raise ValueError("validation loader is empty")
    average_loss = sum(losses) / len(true_labels)
    true_distribution = {str(label): int(true_labels.count(label)) for label in sorted(set(true_labels))}
    predicted_distribution = {
        str(label): int(predicted_labels.count(label)) for label in sorted(set(predicted_labels))
    }
    metrics: Dict[str, object] = {
        "loss": average_loss,
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "precision": precision_score(true_labels, predicted_labels, zero_division=0),
        "recall": recall_score(true_labels, predicted_labels, zero_division=0),
        "f1": f1_score(true_labels, predicted_labels, zero_division=0),
        "confusion_matrix": confusion_matrix(true_labels, predicted_labels, labels=[0, 1]).tolist(),
        "prediction_distribution": {
            "true": true_distribution,
            "predicted": predicted_distribution,
        },
    }
    try:
        metrics["roc_auc"] = roc_auc_score(true_labels, positive_scores)
        metrics["pr_auc"] = average_precision_score(true_labels, positive_scores)
    except ValueError:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics


def fit_local_model(
    model: nn.Module,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    *,
    epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 2026,
    device: str = "cpu",
) -> TrainingResult:
    """Train a model locally and evaluate it after each reproducible run."""

    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    seed_everything(seed)
    torch_device = torch.device(device)
    model.to(torch_device)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = [train_one_epoch(model, train_loader, optimizer, criterion, torch_device) for _ in range(epochs)]
    validation = evaluate_model(model, validation_loader, criterion, torch_device)
    return TrainingResult(losses=losses, validation=validation)


def train_local_model(
    model: nn.Module,
    train_dataset: Dataset,
    *,
    epochs: int = 1,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 2026,
    device: str = "cpu",
) -> List[float]:
    """Train without evaluating on the training data.

    Federated clients use this function so held-out global validation remains
    separate from local optimisation and the official test split is untouched.
    """

    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    seed_everything(seed)
    torch_device = torch.device(device)
    model.to(torch_device)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    return [train_one_epoch(model, loader, optimizer, criterion, torch_device) for _ in range(epochs)]

