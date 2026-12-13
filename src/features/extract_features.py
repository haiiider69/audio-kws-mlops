"""
Stage 2 of the pipeline: convert each 1-second audio clip referenced in the
manifests (produced by src/data/download_data.py) into a fixed-size log-mel
spectrogram, and save everything as a single .npz per split for fast loading.

Usage:
    python src/features/extract_features.py
"""
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import yaml

from src.config import get_labels

LABELS_V1 = ["yes", "no", "up", "down", "stop", "go", "on", "off", "unknown", "silence"]


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def label_to_index(label: str, label_list=LABELS_V1) -> int:
    return label_list.index(label)


def load_fixed_length_waveform(filepath: str, sample_rate: int, clip_duration_sec: float,
                               random_crop: bool = True) -> np.ndarray:
    """Loads audio, resamples if needed, and pads/truncates to a fixed length.

    Background-noise ("silence") files are much longer than 1 second, so for
    those we grab a random 1-second window instead of the whole file.
    At inference time (random_crop=False) we take the centre window instead,
    so the same upload always gets the same prediction.
    """
    target_len = int(sample_rate * clip_duration_sec)
    y, sr = librosa.load(filepath, sr=sample_rate, mono=True)

    if len(y) > target_len:
        if random_crop:
            start = np.random.randint(0, len(y) - target_len + 1)
        else:
            start = (len(y) - target_len) // 2
        y = y[start:start + target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))

    return y


def extract_log_mel(y: np.ndarray, params: dict) -> np.ndarray:
    feat_cfg = params["features"]
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=feat_cfg["sample_rate"],
        n_fft=feat_cfg["n_fft"],
        hop_length=feat_cfg["hop_length"],
        n_mels=feat_cfg["n_mels"],
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # normalize to roughly [-1, 1] so training is stable
    log_mel = log_mel / 80.0
    return log_mel.astype(np.float32)


def process_split(split_name: str, params: dict):
    raw_dir = Path(params["data"]["raw_dir"])
    features_dir = Path(params["features"]["features_dir"])
    features_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = raw_dir / f"manifest_{split_name}.csv"
    df = pd.read_csv(manifest_path)

    labels = get_labels(params)
    X, y_labels = [], []
    for _, row in df.iterrows():
        waveform = load_fixed_length_waveform(
            row["filepath"],
            params["features"]["sample_rate"],
            params["features"]["clip_duration_sec"],
        )
        log_mel = extract_log_mel(waveform, params)
        X.append(log_mel)
        y_labels.append(label_to_index(row["label"], labels))

    X = np.stack(X)              # shape: (N, n_mels, time_frames)
    y_labels = np.array(y_labels, dtype=np.int64)

    out_path = features_dir / f"{split_name}.npz"
    np.savez_compressed(out_path, X=X, y=y_labels)
    print(f"[{split_name}] saved {X.shape[0]} samples, feature shape {X.shape[1:]} -> {out_path}")


def main():
    params = load_params()
    np.random.seed(params["data"]["random_seed"])
    for split_name in ["train", "val", "test"]:
        process_split(split_name, params)


if __name__ == "__main__":
    main()
