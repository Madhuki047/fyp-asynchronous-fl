import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.cnn import PneumoniaCNN, count_parameters
from src.data.pneumonia_mnist import load_pneumonia_mnist
from src.training.local import (
    seed_everything,
    train_one_epoch,
    evaluate_model,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    epochs = args.epochs
    seed = args.seed
    batch_size = 32
    learning_rate = 0.001
    device = torch.device("cpu")

    if epochs < 1:
        parser.error("--epochs must be positive")

    seed_everything(seed)

    datasets = load_pneumonia_mnist(download=False)

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    val_loader = DataLoader(
        datasets["val"],
        batch_size=batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        datasets["test"],
        batch_size=batch_size,
        shuffle=False,
    )

    model = PneumoniaCNN().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    print("Centralised CNN Training")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Training samples: {len(datasets['train'])}")
    print(f"Epochs: {epochs}")
    print(f"Device: {device}")

    initial_metrics = evaluate_model(
        model, val_loader, criterion, device
    )

    history = [
        {
            "epoch": 0,
            "validation": initial_metrics,
        }
    ]

    print(
        f"\nInitial validation accuracy: "
        f"{initial_metrics['accuracy']:.2%}"
    )

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
        )

        history.append({
            "epoch": epoch,
            "training_loss": train_loss,
            "validation": val_metrics,
            "elapsed_seconds": time.perf_counter() - start_time,
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f} | "
            f"Accuracy: {val_metrics['accuracy']:.2%} | "
            f"ROC-AUC: {val_metrics['roc_auc']:.4f}"
        )

    training_duration = time.perf_counter() - start_time

    test_metrics = evaluate_model(
        model,
        test_loader,
        criterion,
        device,
    )

    print("\nFinal Test Results")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]:
        print(f"{metric}: {test_metrics[metric]:.4f}")

    print(f"Training duration: {training_duration:.2f}s")

    output_dir = Path("results/centralised") / (
        f"seed_{seed}_epochs_{epochs}_{time.time_ns()}"
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    results = {
        "configuration": {
            "model": "PneumoniaCNN",
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "optimizer": "Adam",
            "device": str(device),
            "training_samples": len(datasets["train"]),
            "validation_samples": len(datasets["val"]),
            "test_samples": len(datasets["test"]),
        },
        "training_duration_seconds": training_duration,
        "history": history,
        "test_metrics": test_metrics,
    }

    with open(output_dir / "metrics.json", "w") as file:
        json.dump(results, file, indent=2)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "configuration": results["configuration"],
            "test_metrics": test_metrics,
        },
        output_dir / "model.pt",
    )

    print(f"\nResults saved to: {output_dir}")

if __name__ == "__main__":
    main()