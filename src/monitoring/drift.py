"""
Data-drift monitoring with EvidentlyAI.

Idea: the model was trained on spectrograms with a certain distribution
(how much energy is in each frequency band, how loud/quiet the clips are).
If real traffic starts looking different (new microphone, noisy room, new
accent...), accuracy silently drops, and we have no labels in production
to notice. So we watch the INPUTS instead.

How:
  1. Summarise each spectrogram as a row of tabular features:
       mel_00 ... mel_31   mean (normalised) energy of each mel band
       energy_mean/std     overall level and spread of the clip
  2. Reference = a sample of the TRAINING features.
     Current   = what the API received (data/production/requests.csv), or a
                 simulated batch built from the test set.
  3. Evidently's DataDriftPreset measures, per column, the normalised
     Wasserstein distance between reference and current (threshold 0.1 =
     moved by 10% of a standard deviation) and declares DATASET drift when
     >= `drift_share` of columns drifted.
  4. Writes an HTML report (for humans) + a JSON summary (for machines);
     the Prefect flow retrains when drift is detected.

Usage:
    python -m src.monitoring.drift --source simulate --noise 0.0   # clean: expect no drift
    python -m src.monitoring.drift --source simulate --noise 0.5   # noisy: expect drift
    python -m src.monitoring.drift --source api                    # real API traffic
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def feature_columns(n_mels: int) -> list:
    return [f"mel_{i:02d}" for i in range(n_mels)] + ["energy_mean", "energy_std"]


def summarize(X: np.ndarray) -> pd.DataFrame:
    """(N, n_mels, frames) spectrograms -> (N, n_mels + 2) table."""
    if X.ndim == 2:
        X = X[None]
    band_means = X.mean(axis=2)                      # (N, n_mels)
    energy_mean = X.mean(axis=(1, 2))[:, None]
    energy_std = X.std(axis=(1, 2))[:, None]
    data = np.hstack([band_means, energy_mean, energy_std])
    return pd.DataFrame(data, columns=feature_columns(X.shape[1]))


def append_csv_row(path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def log_request(log_mel: np.ndarray, label: str, confidence: float, log_path: str,
                prediction_id: str = "") -> None:
    """Called by the API on every prediction: append one summary row."""
    row = summarize(log_mel).iloc[0].round(5).to_dict()
    row.update(timestamp=datetime.now(timezone.utc).isoformat(), prediction_id=prediction_id,
               predicted_label=label, confidence=confidence)
    append_csv_row(log_path, row)


def run_quality_check(params: dict) -> dict:
    """Model-quality / CONCEPT-drift check from user feedback.

    Data drift (above) watches inputs and needs no labels. But the
    relationship between input and correct label can change too (concept
    drift), and only labels reveal that. The API's /feedback endpoint
    collects true labels for some predictions; here we compare the live
    accuracy on the most recent feedback with the offline test accuracy.
    A drop larger than `max_accuracy_drop` = degraded model -> retrain.
    """
    mon = params["monitoring"]
    path = Path(mon["feedback_log"])
    baseline = json.loads(Path(params["evaluate"]["metrics_file"]).read_text())["test_accuracy"]
    summary = {"baseline_test_accuracy": baseline, "checked_at": datetime.now(timezone.utc).isoformat()}
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["correct"])
    recent = df.tail(mon["feedback_window"])
    if len(recent) < mon["min_feedback_samples"]:
        summary.update(degraded=False, skipped=True,
                       reason=f"only {len(recent)} feedback labels (< {mon['min_feedback_samples']})")
    else:
        live = float(recent["correct"].astype(float).mean())
        drop = baseline - live
        summary.update(skipped=False, n_feedback=len(recent), live_accuracy=live,
                       accuracy_drop=drop, degraded=bool(drop > mon["max_accuracy_drop"]))
    Path(mon["report_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(mon["report_dir"]) / "quality_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def simulate_background_noise(X: np.ndarray, level: float, seed: int = 0) -> np.ndarray:
    """Imitate clips recorded in a noisy room.

    Features are log-mel / 80, in [-1, 0]: 0 = loudest point of the clip,
    -1 = 80 dB quieter. Background noise fills in the quiet parts, i.e. it
    raises the "floor" of the spectrogram. level=0 -> unchanged,
    level=1 -> floor at about -0.2 (very noisy).
    """
    if level <= 0:
        return X.copy()
    rng = np.random.default_rng(seed)
    floor = -1.0 + 0.8 * level
    noise = floor + 0.05 * rng.standard_normal(X.shape)
    return np.clip(np.maximum(X, noise), -1.0, 0.0).astype(np.float32)


def reference_data(params: dict) -> pd.DataFrame:
    data = np.load(Path(params["features"]["features_dir"]) / "train.npz")
    X = data["X"]
    n = min(params["monitoring"]["reference_sample_size"], len(X))
    idx = np.random.default_rng(params["data"]["random_seed"]).choice(len(X), n, replace=False)
    return summarize(X[idx])


def current_data(params: dict, source: str, noise: float) -> pd.DataFrame:
    cols = feature_columns(params["features"]["n_mels"])
    if source == "api":
        log_path = Path(params["monitoring"]["production_log"])
        if not log_path.exists():
            return pd.DataFrame(columns=cols)
        # sliding window: judge the most recent traffic, not everything since day one
        return pd.read_csv(log_path)[cols].tail(params["monitoring"]["current_window"])
    if source == "simulate":
        X = np.load(Path(params["features"]["features_dir"]) / "test.npz")["X"]
        return summarize(simulate_background_noise(X, noise))
    raise ValueError(f"unknown source {source!r} (use 'api' or 'simulate')")


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, drift_share: float,
                 report_path=None, stattest: str = "wasserstein",
                 stattest_threshold: float = 0.1) -> dict:
    """Run Evidently's DataDriftPreset; return the dataset-level verdict.

    Default test = normalised Wasserstein distance (how far the distribution
    moved, in units of the reference std), threshold 0.1. We judge drift by
    EFFECT SIZE rather than p-values: with enough samples a significance test
    (e.g. Kolmogorov-Smirnov) flags even meaningless tiny differences.
    """
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    report = Report(metrics=[DataDriftPreset(drift_share=drift_share, stattest=stattest,
                                             stattest_threshold=stattest_threshold)])
    report.run(reference_data=reference, current_data=current)
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(report_path))

    for metric in report.as_dict()["metrics"]:
        res = metric["result"]
        if "dataset_drift" in res:  # the DatasetDriftMetric inside the preset
            return {
                "dataset_drift": bool(res["dataset_drift"]),
                "drifted_columns": int(res["number_of_drifted_columns"]),
                "total_columns": int(res["number_of_columns"]),
                "share_drifted": float(res["share_of_drifted_columns"]),
            }
    raise RuntimeError("DatasetDriftMetric not found in Evidently report")


def run_drift_check(params: dict, source: str = "api", noise=None) -> dict:
    mon = params["monitoring"]
    noise = mon["simulated_noise_level"] if noise is None else noise
    report_dir = Path(mon["report_dir"])

    current = current_data(params, source, noise)
    if len(current) < mon["min_current_samples"]:
        summary = {"dataset_drift": False, "skipped": True,
                   "reason": f"only {len(current)} current samples "
                             f"(< {mon['min_current_samples']})"}
    else:
        summary = detect_drift(reference_data(params), current, mon["drift_share"],
                               report_dir / "drift_report.html",
                               stattest=mon["stattest"],
                               stattest_threshold=mon["stattest_threshold"])
        summary.update(skipped=False, n_current=len(current))
    summary.update(source=source, noise=noise if source == "simulate" else None,
                   checked_at=datetime.now(timezone.utc).isoformat())

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    from src.config import load_params

    parser = argparse.ArgumentParser(description="EvidentlyAI drift check")
    parser.add_argument("--source", choices=["api", "simulate"], default="simulate")
    parser.add_argument("--noise", type=float, default=None,
                        help="simulated noise level 0..1 (only for --source simulate)")
    args = parser.parse_args()

    summary = run_drift_check(load_params(), args.source, args.noise)
    print(json.dumps(summary, indent=2))
    print("DRIFT DETECTED" if summary["dataset_drift"] else "No drift detected")


if __name__ == "__main__":
    main()
