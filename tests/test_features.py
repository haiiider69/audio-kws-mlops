import numpy as np
import pytest

from src.features.extract_features import extract_log_mel

TEST_PARAMS = {
    "features": {
        "sample_rate": 16000,
        "n_fft": 512,
        "hop_length": 512,
        "n_mels": 32,
        "clip_duration_sec": 1.0,
    }
}


def test_extract_log_mel_output_shape():
    sample_rate = TEST_PARAMS["features"]["sample_rate"]
    y = np.random.uniform(-1, 1, sample_rate).astype(np.float32)  # 1 second of noise

    features = extract_log_mel(y, TEST_PARAMS)

    assert features.shape[0] == TEST_PARAMS["features"]["n_mels"]
    assert features.ndim == 2


def test_extract_log_mel_no_nans_or_infs():
    sample_rate = TEST_PARAMS["features"]["sample_rate"]
    y = np.random.uniform(-1, 1, sample_rate).astype(np.float32)

    features = extract_log_mel(y, TEST_PARAMS)

    assert not np.isnan(features).any()
    assert not np.isinf(features).any()


def test_extract_log_mel_silence_input():
    # all-zero waveform (true silence) shouldn't break the extractor
    sample_rate = TEST_PARAMS["features"]["sample_rate"]
    y = np.zeros(sample_rate, dtype=np.float32)

    features = extract_log_mel(y, TEST_PARAMS)

    assert not np.isnan(features).any()
