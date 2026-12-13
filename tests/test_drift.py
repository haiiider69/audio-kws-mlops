import numpy as np
import pandas as pd

from src.monitoring.drift import (
    detect_drift, feature_columns, log_request, simulate_background_noise, summarize,
)


def fake_spectrograms(n, seed):
    """Speech-like log-mel features in [-1, 0]: mostly quiet, some loud regions."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, -0.6, size=(n, 32, 32))
    X[:, 4:16, 8:24] = rng.uniform(-0.4, 0.0, size=(n, 12, 16))
    return X.astype(np.float32)


def test_summarize_shape_and_columns():
    df = summarize(fake_spectrograms(10, 0))
    assert df.shape == (10, 34)
    assert list(df.columns) == feature_columns(32)


def test_summarize_single_spectrogram():
    assert summarize(fake_spectrograms(1, 0)[0]).shape == (1, 34)


def test_noise_simulation_raises_floor_and_stays_in_range():
    X = fake_spectrograms(20, 0)
    noisy = simulate_background_noise(X, level=0.5)
    assert noisy.min() >= -1.0 and noisy.max() <= 0.0
    assert noisy.mean() > X.mean()
    assert np.array_equal(simulate_background_noise(X, level=0.0), X)


def test_no_drift_on_same_distribution():
    ref = summarize(fake_spectrograms(500, 1))
    cur = summarize(fake_spectrograms(300, 2))
    assert detect_drift(ref, cur, drift_share=0.5)["dataset_drift"] is False


def test_drift_detected_on_noisy_data():
    ref = summarize(fake_spectrograms(500, 1))
    cur = summarize(simulate_background_noise(fake_spectrograms(300, 2), level=0.5))
    result = detect_drift(ref, cur, drift_share=0.5)
    assert result["dataset_drift"] is True
    assert result["share_drifted"] >= 0.5


def test_log_request_appends_rows(tmp_path):
    log = tmp_path / "requests.csv"
    X = fake_spectrograms(2, 0)
    log_request(X[0], "yes", 0.9, str(log))
    log_request(X[1], "no", 0.8, str(log))
    df = pd.read_csv(log)
    assert len(df) == 2
    assert set(feature_columns(32)) <= set(df.columns)
    assert list(df["predicted_label"]) == ["yes", "no"]
