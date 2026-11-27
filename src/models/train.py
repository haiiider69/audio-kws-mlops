"""
Stage 3 of the pipeline: train KeywordCNN on the extracted features and log
everything (params, metrics, the model itself) to MLflow.

Usage:
    python src/models/train.py
"""
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.models.model import build_model, count_parameters


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_split(features_dir: Path, split_name: str) -> TensorDataset:
    data = np.load(features_dir / f"{split_name}.npz")
    X = torch.from_numpy(data["X"])
    y = torch.from_numpy(data["y"])
    return TensorDataset(X, y)


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            correct += (logits.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)

    return total_loss / total, correct / total


def main():
    params = load_params()
    train_cfg = params["train"]
    features_dir = Path(params["features"]["features_dir"])
    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = train_cfg["device"] if torch.cuda.is_available() or train_cfg["device"] == "cpu" else "cpu"

    train_ds = load_split(features_dir, "train")
    val_ds = load_split(features_dir, "val")
    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"], shuffle=False)

    model = build_model(params).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    mlflow.set_experiment(train_cfg["mlflow_experiment"])
    with mlflow.start_run():
        mlflow.log_params({
            **{f"model.{k}": v for k, v in params["model"].items()},
            **{f"features.{k}": v for k, v in params["features"].items()},
            **{f"train.{k}": v for k, v in train_cfg.items()},
            "n_parameters": count_parameters(model),
        })

        best_val_acc = 0.0
        for epoch in range(1, train_cfg["epochs"] + 1):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)

            mlflow.log_metrics({
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
            }, step=epoch)
            print(f"Epoch {epoch:02d} | train_loss {train_loss:.4f} train_acc {train_acc:.4f} "
                  f"| val_loss {val_loss:.4f} val_acc {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_path = checkpoint_dir / "best_model.pt"
                torch.save(model.state_dict(), best_path)

        mlflow.log_metric("best_val_acc", best_val_acc)
        input_example = next(iter(train_loader))[0][:1].numpy()
        mlflow.pytorch.log_model(model, artifact_path="model", input_example=input_example)
        print(f"Best val accuracy: {best_val_acc:.4f}. Checkpoint saved to {checkpoint_dir / 'best_model.pt'}")
        # NOTE for Khaled: promote this run to the MLflow Model Registry here
        # once we agree on a promotion threshold (e.g. best_val_acc > 0.85).


if __name__ == "__main__":
    main()
