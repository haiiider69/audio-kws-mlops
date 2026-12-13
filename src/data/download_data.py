"""
Stage 1 of the pipeline: download Google Speech Commands (v0.02), keep only
the keyword classes defined in params.yaml (+ "unknown" + "silence"), cap the
number of samples per class, and write train/val/test manifests as CSVs.

This keeps the dataset small on purpose (see README) so the full pipeline
stays fast to iterate on.

Usage:
    python src/data/download_data.py
"""
import random
import shutil
from pathlib import Path

import pandas as pd
import torchaudio
import yaml


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def download_speech_commands(raw_dir: Path) -> Path:
    """Downloads (or reuses a cached copy of) the SpeechCommands dataset.

    torchaudio handles the download + extraction for us. The dataset root
    ends up at `raw_dir/SpeechCommands/speech_commands_v0.02`.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    dataset = torchaudio.datasets.SPEECHCOMMANDS(
        root=str(raw_dir), download=True, subset=None
    )
    return Path(dataset._path)


def build_manifest(dataset_root: Path, params: dict) -> pd.DataFrame:
    """Walks the dataset folder structure and builds a flat manifest of
    (filepath, label) pairs, filtered + capped according to params.yaml.
    """
    random.seed(params["data"]["random_seed"])
    keywords = set(params["data"]["keywords"])
    samples_per_class = params["data"]["samples_per_class"]

    all_class_dirs = [
        d for d in dataset_root.iterdir()
        if d.is_dir() and not d.name.startswith("_")
    ]

    rows = []

    for class_dir in all_class_dirs:
        label = class_dir.name
        if label not in keywords:
            continue  # goes into "unknown" bucket below
        wavs = list(class_dir.glob("*.wav"))
        random.shuffle(wavs)
        wavs = wavs[:samples_per_class]
        for w in wavs:
            rows.append({"filepath": str(w), "label": label})

    if params["data"]["include_unknown"]:
        other_dirs = [d for d in all_class_dirs if d.name not in keywords]
        unknown_wavs = []
        for d in other_dirs:
            unknown_wavs.extend(list(d.glob("*.wav")))
        random.shuffle(unknown_wavs)
        unknown_wavs = unknown_wavs[:samples_per_class]
        for w in unknown_wavs:
            rows.append({"filepath": str(w), "label": "unknown"})

    if params["data"]["include_silence"]:
        bg_dir = dataset_root / "_background_noise_"
        bg_files = list(bg_dir.glob("*.wav")) if bg_dir.exists() else []
        if bg_files:
            # each long noise file is listed many times; feature extraction
            # takes a different random 1 s crop each time -> balanced class
            repeats_per_file = max(1, samples_per_class // len(bg_files))
            for w in bg_files:
                for _ in range(repeats_per_file):
                    rows.append({"filepath": str(w), "label": "silence"})

    return pd.DataFrame(rows)


def split_manifest(df: pd.DataFrame, params: dict) -> dict:
    val_split = params["data"]["val_split"]
    test_split = params["data"]["test_split"]
    seed = params["data"]["random_seed"]

    train_frames, val_frames, test_frames = [], [], []

    for label, group in df.groupby("label"):
        group = group.sample(frac=1, random_state=seed).reset_index(drop=True)
        n = len(group)
        n_val = int(n * val_split)
        n_test = int(n * test_split)
        val_frames.append(group.iloc[:n_val])
        test_frames.append(group.iloc[n_val:n_val + n_test])
        train_frames.append(group.iloc[n_val + n_test:])

    return {
        "train": pd.concat(train_frames).reset_index(drop=True),
        "val": pd.concat(val_frames).reset_index(drop=True),
        "test": pd.concat(test_frames).reset_index(drop=True),
    }


def main():
    params = load_params()
    raw_dir = Path(params["data"]["raw_dir"])

    print(f"Downloading Speech Commands into {raw_dir} ...")
    dataset_root = download_speech_commands(raw_dir)

    print("Building manifest from dataset folder structure ...")
    manifest = build_manifest(dataset_root, params)
    print(f"Total clips selected: {len(manifest)}")
    print(manifest["label"].value_counts())

    splits = split_manifest(manifest, params)
    for split_name, split_df in splits.items():
        out_path = raw_dir / f"manifest_{split_name}.csv"
        split_df.to_csv(out_path, index=False)
        print(f"Wrote {len(split_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
