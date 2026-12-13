import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import src.api.main as api
from src.models.model import build_model


@pytest.fixture
def client(monkeypatch, tmp_path):
    # Serve an untrained model so the test needs no checkpoint or registry,
    # and keep request logs out of the repo.
    def fake_load_model():
        model = build_model(api.PARAMS).eval()
        api._state.update(model=model, source="test", version="0")
        return model

    monkeypatch.setattr(api, "load_model", fake_load_model)
    monkeypatch.setattr(api, "LOG_REQUESTS", True)
    monkeypatch.setitem(api.PARAMS["monitoring"], "production_log",
                        str(tmp_path / "requests.csv"))
    api._state.update(model=None, source=None, version=None)
    return TestClient(api.app)


def wav_bytes(seconds=1.0, sr=16000):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_known_label(client, tmp_path):
    r = client.post("/predict", files={"file": ("clip.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in api.LABELS
    assert 0.0 <= body["confidence"] <= 1.0
    assert (tmp_path / "requests.csv").exists()  # request logged for drift monitoring


def test_predict_is_deterministic_for_long_clips(client):
    data = wav_bytes(seconds=3.0)
    a = client.post("/predict", files={"file": ("a.wav", data, "audio/wav")}).json()
    b = client.post("/predict", files={"file": ("b.wav", data, "audio/wav")}).json()
    assert (a["label"], a["confidence"]) == (b["label"], b["confidence"])
    assert a["prediction_id"] != b["prediction_id"]


def test_predict_rejects_empty_and_garbage(client):
    assert client.post("/predict", files={"file": ("x.wav", b"", "audio/wav")}).status_code == 400
    assert client.post("/predict",
                       files={"file": ("x.wav", b"not audio", "audio/wav")}).status_code == 400


def test_filename_is_not_used_as_path(client):
    r = client.post("/predict",
                    files={"file": ("../../etc/evil.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200


def test_feedback_updates_live_accuracy(client):
    pred = client.post("/predict", files={"file": ("a.wav", wav_bytes(), "audio/wav")}).json()
    r = client.post("/feedback", json={"prediction_id": pred["prediction_id"],
                                       "true_label": pred["label"]})
    assert r.status_code == 200
    assert r.json()["correct"] is True
    assert client.post("/feedback", json={"prediction_id": "nope",
                                          "true_label": "yes"}).status_code == 404
    assert client.post("/feedback", json={"prediction_id": pred["prediction_id"],
                                          "true_label": "banana"}).status_code == 400


def test_metrics_endpoint_exposes_system_and_model_metrics(client):
    client.post("/predict", files={"file": ("a.wav", wav_bytes(), "audio/wav")})
    text = client.get("/metrics").text
    for name in ["kws_http_request_duration_seconds", "kws_process_cpu_percent",
                 "kws_predictions_total", "kws_prediction_confidence", "kws_live_accuracy"]:
        assert name in text
