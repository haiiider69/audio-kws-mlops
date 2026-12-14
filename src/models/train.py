"""
Stage 3 of the pipeline: train KeywordCNN on the extracted features and log
everything (params, metrics, the model itself) to MLflow.

Usage:
    python src/models/train.py
"""
import json
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.config import setup_mlflow
from src.models.model import build_model, count_parameters


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_split(features_dir: Path, split_name: str) -> TensorDataset:
    data = np.load(features_dir / f"{split_name}.npz")
    X = torch.from_numpy(data["X"])
    y = torch.from_numpy(data["y"])
    return TensorDataset(X, y)

class SpecAugmentDataset(torch.utils.data.Dataset):
    """Wraps a dataset and applies SpecAugment-lite on the fly: zeroes out
    one random contiguous frequency band and one random contiguous time
    band per sample. Only meant for the TRAINING split — because it's
    applied per __getitem__ call (not pre-computed), every epoch sees a
    different masked view of the same clip, which is what makes this work
    as regularization rather than just corrupting the data once.
    """
    def __init__(self, base_dataset, freq_mask_bins: int = 0, time_mask_frames: int = 0):
        self.base_dataset = base_dataset
        self.freq_mask_bins = freq_mask_bins
        self.time_mask_frames = time_mask_frames

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        x = x.clone()
        n_mels, n_frames = x.shape

        if self.freq_mask_bins > 0:
            width = min(self.freq_mask_bins, n_mels)
            f0 = torch.randint(0, n_mels - width + 1, (1,)).item()
            x[f0:f0 + width, :] = 0.0

        if self.time_mask_frames > 0:
            width = min(self.time_mask_frames, n_frames)
            t0 = torch.randint(0, n_frames - width + 1, (1,)).item()
            x[:, t0:t0 + width] = 0.0

        return x, y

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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            correct += (logits.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)

    return total_loss / total, correct / total


def main():
    params = load_params()
    seed = params["data"]["random_seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_cfg = params["train"]
    features_dir = Path(params["features"]["features_dir"])
    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = train_cfg["device"] if torch.cuda.is_available() or train_cfg["device"] == "cpu" else "cpu"

    train_ds = load_split(features_dir, "train")
    val_ds = load_split(features_dir, "val")

    if train_cfg.get("augment", False):
        train_ds = SpecAugmentDataset(
            train_ds,
            freq_mask_bins=train_cfg.get("freq_mask_bins", 0),
            time_mask_frames=train_cfg.get("time_mask_frames", 0),
        )

    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"], shuffle=False)

    model = build_model(params).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg["epochs"]
    )
    
    setup_mlflow(params)
    mlflow.set_experiment(train_cfg["mlflow_experiment"])
    m = params["model"]
    run_name = (f"cnn{m['conv1_filters']}-{m['conv2_filters']}-{m['conv3_filters']}"
                f"_lr{train_cfg['learning_rate']}_ep{train_cfg['epochs']}"
                f"{'_aug' if train_cfg.get('augment') else ''}")
    # log_system_metrics: MLflow samples CPU / RAM / disk / network every 10 s
    # during training (system-level monitoring of the training job).
    with mlflow.start_run(run_name=run_name, log_system_metrics=True) as run:
        mlflow.log_params({
            **{f"model.{k}": v for k, v in params["model"].items()},
            **{f"features.{k}": v for k, v in params["features"].items()},
            **{f"train.{k}": v for k, v in train_cfg.items()},
            "n_parameters": count_parameters(model),
        })

        best_val_acc = 0.0
        best_path = checkpoint_dir / "best_model.pt"
        for epoch in range(1, train_cfg["epochs"] + 1):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
            scheduler.step()

            mlflow.log_metrics({
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
                "learning_rate": scheduler.get_last_lr()[0],
            }, step=epoch)
            print(f"Epoch {epoch:02d} | train_loss {train_loss:.4f} train_acc {train_acc:.4f} "
                  f"| val_loss {val_loss:.4f} val_acc {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_path)

        mlflow.log_metric("best_val_acc", best_val_acc)

        # Log the BEST checkpoint (the one evaluate.py tests and the API serves),
        # not the weights from the last epoch.
        model.load_state_dict(torch.load(best_path, map_location=device))
        model.to("cpu").eval()
        input_example = next(iter(val_loader))[0][:1].numpy()
        mlflow.pytorch.log_model(model, artifact_path="model", input_example=input_example)

        # evaluate.py logs test metrics into this same run, and promote.py
        # registers this run's model, so hand them the run id.
        run_info = {"run_id": run.info.run_id, "best_val_acc": best_val_acc}
        with open(train_cfg["run_info_file"], "w") as f:
            json.dump(run_info, f, indent=2)
        print(f"Best val accuracy: {best_val_acc:.4f}. Checkpoint saved to {best_path}")
        print(f"MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
