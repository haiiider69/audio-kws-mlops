"""
Stage 4 of the pipeline: evaluate the trained model on the held-out test set,
save a confusion matrix + metrics.json, and log the results to MLflow.

Usage:
    python src/models/evaluate.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from torch.utils.data import DataLoader

from src.models.model import build_model
from src.models.train import load_split

LABELS_V1 = ["yes", "no", "up", "down", "stop", "go", "on", "off", "unknown", "silence"]


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    train_cfg = params["train"]
    eval_cfg = params["evaluate"]
    features_dir = Path(params["features"]["features_dir"])
    checkpoint_path = Path(train_cfg["checkpoint_dir"]) / "best_model.pt"

    device = "cpu"
    model = build_model(params)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    test_ds = load_split(features_dir, "test")
    test_loader = DataLoader(test_ds, batch_size=train_cfg["batch_size"], shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.tolist())
            all_labels.extend(y_batch.tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    metrics = {"test_accuracy": acc, "test_f1_macro": f1}
    Path(eval_cfg["metrics_file"]).parent.mkdir(parents=True, exist_ok=True)
    with open(eval_cfg["metrics_file"], "w") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS_V1)))
    ax.set_yticks(range(len(LABELS_V1)))
    ax.set_xticklabels(LABELS_V1, rotation=45, ha="right")
    ax.set_yticklabels(LABELS_V1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix — test set")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(eval_cfg["confusion_matrix_file"])

    print(f"Test accuracy: {acc:.4f} | Test F1 (macro): {f1:.4f}")

    mlflow.set_experiment(train_cfg["mlflow_experiment"])
    with mlflow.start_run(run_name="evaluate_test_set"):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(eval_cfg["confusion_matrix_file"])


if __name__ == "__main__":
    main()
