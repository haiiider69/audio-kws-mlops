"""
Stage 4 of the pipeline: evaluate the trained model on the held-out test set,
save a confusion matrix + metrics.json, and log the results to MLflow.

The test metrics are logged into the SAME MLflow run that trained the model
(its id comes from models/train_run.json), so one run holds the parameters,
the learning curves, the model artifact and the test score together. That
is what promote.py reads when deciding whether to promote.

Usage:
    python -m src.models.evaluate
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed (CI, Docker)
import matplotlib.pyplot as plt
import mlflow
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.config import get_labels, load_params, setup_mlflow
from src.models.model import build_model
from src.models.train import load_split


def main():
    params = load_params()
    labels = get_labels(params)
    train_cfg = params["train"]
    eval_cfg = params["evaluate"]
    features_dir = Path(params["features"]["features_dir"])
    checkpoint_path = Path(train_cfg["checkpoint_dir"]) / "best_model.pt"

    model = build_model(params)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    test_ds = load_split(features_dir, "test")
    test_loader = DataLoader(test_ds, batch_size=train_cfg["batch_size"], shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = model(X_batch).argmax(dim=1)
            all_preds.extend(preds.tolist())
            all_labels.extend(y_batch.tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    per_class_f1 = f1_score(all_labels, all_preds, average=None, labels=list(range(len(labels))))

    metrics = {"test_accuracy": acc, "test_f1_macro": f1}
    Path(eval_cfg["metrics_file"]).parent.mkdir(parents=True, exist_ok=True)
    with open(eval_cfg["metrics_file"], "w") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix — test set")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(eval_cfg["confusion_matrix_file"])

    print(f"Test accuracy: {acc:.4f} | Test F1 (macro): {f1:.4f}")
    for name, score in zip(labels, per_class_f1):
        print(f"  F1 {name:>8s}: {score:.3f}")

    setup_mlflow(params)
    mlflow.set_experiment(train_cfg["mlflow_experiment"])
    run_info_path = Path(train_cfg["run_info_file"])
    run_id = json.loads(run_info_path.read_text())["run_id"] if run_info_path.exists() else None
    # Reopen the training run if we know it; otherwise fall back to a new run.
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else "evaluate_test_set"):
        mlflow.log_metrics(metrics)
        mlflow.log_metrics({f"test_f1_{n}": float(s) for n, s in zip(labels, per_class_f1)})
        mlflow.log_artifact(eval_cfg["confusion_matrix_file"])


if __name__ == "__main__":
    main()
