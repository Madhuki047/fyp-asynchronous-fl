"""Tests for the Stage 1b CNN and local training utilities."""

import torch
from torch.utils.data import TensorDataset

from src.models import PneumoniaCNN, count_parameters
from src.training import evaluate_model, fit_local_model, seed_everything


def _toy_dataset():
    torch.manual_seed(11)
    images = torch.zeros((32, 1, 28, 28))
    labels = torch.arange(32) % 2
    images[labels == 1, :, :14, :14] = 1.0
    images[labels == 0, :, 14:, 14:] = 1.0
    return TensorDataset(images, labels)


def test_model_output_shape_and_parameter_count():
    model = PneumoniaCNN()
    logits = model(torch.randn(5, 1, 28, 28))
    assert logits.shape == (5, 2)
    assert count_parameters(model) == 105346


def test_evaluation_loss_and_metrics_are_finite():
    dataset = _toy_dataset()
    model = PneumoniaCNN()
    result = evaluate_model(model, torch.utils.data.DataLoader(dataset, batch_size=8), torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert len(result["confusion_matrix"]) == 2
    assert all(len(row) == 2 for row in result["confusion_matrix"])


def test_controlled_training_reduces_loss_and_is_reproducible():
    train_data = _toy_dataset()
    validation_data = _toy_dataset()
    seed_everything(5)
    first = fit_local_model(PneumoniaCNN(), train_data, validation_data, epochs=3, batch_size=8, learning_rate=0.01, seed=5)
    seed_everything(5)
    second = fit_local_model(PneumoniaCNN(), train_data, validation_data, epochs=3, batch_size=8, learning_rate=0.01, seed=5)
    assert all(torch.isfinite(torch.tensor(loss)) for loss in first.losses)
    assert first.losses[-1] < first.losses[0]
    assert first.losses == second.losses
    assert set(first.validation) >= {
        "loss", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "confusion_matrix", "prediction_distribution",
    }

