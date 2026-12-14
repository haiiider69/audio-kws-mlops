"""
Inference API for the keyword spotter.

Model loading order:
  1. `models:/<registered_model_name>@production` from the MLflow Model
     Registry: whatever promote.py last approved.
  2. Fallback: the local checkpoint models/best_model.pt (e.g. inside a
     Docker image with no MLflow server reachable).

Monitoring:
  - GET /metrics      Prometheus metrics, scraped every 5 s by Prometheus and
                      shown in Grafana (monitoring/docker-compose.yml):
                        system: request rate, latency, errors, CPU, RAM
                        model:  predictions per class, confidence histogram,
                                live accuracy (from /feedback), drift status
  - every prediction appends its feature summary to a CSV log, which
    src/monitoring/drift.py compares to the training data (data drift)
  - POST /feedback    true label for a past prediction -> live accuracy
                      (model quality / concept drift)

Usage:
    uvicorn src.api.main:app --reload
    curl -F "file=@clip.wav" http://127.0.0.1:8000/predict
"""
import json
import os
import tempfile
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)
from pydantic import BaseModel

from src.config import get_labels, load_params, setup_mlflow
from src.features.extract_features import extract_log_mel, load_fixed_length_waveform
from src.models.model import build_model
from src.monitoring.drift import append_csv_row, log_request

PARAMS = load_params()
LABELS = get_labels(PARAMS)
LOG_REQUESTS = os.environ.get("KWS_LOG_REQUESTS", "1") == "1"

app = FastAPI(title="Audio Keyword Spotting API")

# What is currently being served, so /model-info can show it.
_state = {"model": None, "source": None, "version": None}

# ---------------------------------------------------------------- metrics ---
# System level
REQUESTS = Counter("kws_http_requests_total", "HTTP requests", ["endpoint", "status"])
LATENCY = Histogram("kws_http_request_duration_seconds", "Request latency", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
PROC_CPU = Gauge("kws_process_cpu_percent", "API process CPU usage (% of all cores)")
PROC_MEM = Gauge("kws_process_memory_bytes", "API process resident memory (bytes)")
HOST_CPU = Gauge("kws_host_cpu_percent", "Host CPU usage (%)")
HOST_MEM = Gauge("kws_host_memory_percent", "Host memory usage (%)")
# Model level
PREDICTIONS = Counter("kws_predictions_total", "Predictions per class", ["label"])
CONFIDENCE = Histogram("kws_prediction_confidence", "Confidence of the predicted class",
                       buckets=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
MODEL_VERSION = Gauge("kws_model_version", "Registry version currently served (0 = local file)")
FEEDBACK = Counter("kws_feedback_total", "Feedback received", ["correct"])
LIVE_ACC = Gauge("kws_live_accuracy", "Accuracy over the last N feedback labels")
BASELINE_ACC = Gauge("kws_baseline_test_accuracy", "Offline test accuracy of the pipeline model")
DRIFT_FLAG = Gauge("kws_data_drift_detected", "1 if the last Evidently check found drift")
DRIFT_SHARE = Gauge("kws_data_drift_share", "Share of drifted feature columns (last check)")

_proc = psutil.Process()
_recent_predictions = OrderedDict()  # prediction_id -> label (bounded)
_feedback_window = deque(maxlen=PARAMS["monitoring"]["feedback_window"])


@app.middleware("http")
async def track_requests(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        endpoint = request.url.path
        if endpoint != "/metrics":
            LATENCY.labels(endpoint).observe(time.perf_counter() - start)
            REQUESTS.labels(endpoint, str(status)).inc()


def _refresh_gauges():
    # psutil sums per-core usage (e.g. 400% on 4 cores); normalise to 0-100%
    PROC_CPU.set(_proc.cpu_percent(interval=None) / (psutil.cpu_count() or 1))
    PROC_MEM.set(_proc.memory_info().rss)
    HOST_CPU.set(psutil.cpu_percent(interval=None))
    HOST_MEM.set(psutil.virtual_memory().percent)
    report_dir = Path(PARAMS["monitoring"]["report_dir"])
    drift_file = report_dir / "drift_summary.json"
    if drift_file.exists():
        d = json.loads(drift_file.read_text())
        DRIFT_FLAG.set(1 if d.get("dataset_drift") else 0)
        DRIFT_SHARE.set(d.get("share_drifted", 0.0))
    metrics_file = Path(PARAMS["evaluate"]["metrics_file"])
    if metrics_file.exists():
        BASELINE_ACC.set(json.loads(metrics_file.read_text())["test_accuracy"])


@app.get("/metrics")
def metrics():
    _refresh_gauges()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ----------------------------------------------------------- model loading ---
def _load_from_registry():
    import mlflow
    from mlflow.tracking import MlflowClient

    setup_mlflow(PARAMS)
    name = PARAMS["mlflow"]["registered_model_name"]
    alias = PARAMS["mlflow"]["production_alias"]
    version = MlflowClient().get_model_version_by_alias(name, alias).version
    model = mlflow.pytorch.load_model(f"models:/{name}@{alias}", map_location="cpu")
    return model, f"mlflow-registry:{name}@{alias}", version


def _load_from_checkpoint():
    model = build_model(PARAMS)
    ckpt = Path(PARAMS["train"]["checkpoint_dir"]) / "best_model.pt"
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model, f"local-checkpoint:{ckpt}", None


def load_model():
    try:
        model, source, version = _load_from_registry()
    except Exception as e:  # no registry, no alias yet, server unreachable...
        print(f"Registry load failed ({e.__class__.__name__}: {e}); using local checkpoint.")
        model, source, version = _load_from_checkpoint()
    model.eval()
    _state.update(model=model, source=source, version=version)
    MODEL_VERSION.set(int(version) if version else 0)
    print(f"Serving model from {source} (version {version})")
    return model


def get_model():
    if _state["model"] is None:
        load_model()
    return _state["model"]


# --------------------------------------------------------------- endpoints ---
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state["model"] is not None}


@app.get("/model-info")
def model_info():
    get_model()
    return {"source": _state["source"], "version": _state["version"], "labels": LABELS}


@app.post("/reload-model")
def reload_model():
    """Pick up a newly promoted model without restarting the server
    (called by the retraining flow after a promotion)."""
    load_model()
    return {"source": _state["source"], "version": _state["version"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    # Use a server-chosen temp name, never the client's filename (path
    # traversal), and always clean up.
    suffix = Path(file.filename or "").suffix or ".wav"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        waveform = load_fixed_length_waveform(
            tmp_path,
            PARAMS["features"]["sample_rate"],
            PARAMS["features"]["clip_duration_sec"],
            random_crop=False,  # deterministic: same file -> same answer
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {e}")
    finally:
        os.remove(tmp_path)

    log_mel = extract_log_mel(waveform, PARAMS)
    x = torch.from_numpy(log_mel).unsqueeze(0)  # add batch dim

    model = get_model()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0)
    pred_idx = int(probs.argmax())
    label, confidence = LABELS[pred_idx], round(float(probs[pred_idx]), 4)

    prediction_id = uuid.uuid4().hex
    _recent_predictions[prediction_id] = label
    if len(_recent_predictions) > 10_000:
        _recent_predictions.popitem(last=False)
    PREDICTIONS.labels(label).inc()
    CONFIDENCE.observe(confidence)

    if LOG_REQUESTS:
        log_request(log_mel, label, confidence, PARAMS["monitoring"]["production_log"],
                    prediction_id=prediction_id)

    return {"prediction_id": prediction_id, "label": label, "confidence": confidence,
            "model_version": _state["version"]}


class Feedback(BaseModel):
    prediction_id: str
    true_label: str


@app.post("/feedback")
def feedback(fb: Feedback):
    """Ground truth for a past prediction (e.g. the user corrects it).
    Feeds live accuracy, the model-quality / concept-drift signal."""
    if fb.true_label not in LABELS:
        raise HTTPException(status_code=400, detail=f"true_label must be one of {LABELS}")
    predicted = _recent_predictions.get(fb.prediction_id)
    if predicted is None:
        raise HTTPException(status_code=404, detail="Unknown or expired prediction_id")

    correct = predicted == fb.true_label
    _feedback_window.append(correct)
    FEEDBACK.labels(str(correct).lower()).inc()
    LIVE_ACC.set(sum(_feedback_window) / len(_feedback_window))
    if LOG_REQUESTS:
        append_csv_row(PARAMS["monitoring"]["feedback_log"], {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prediction_id": fb.prediction_id, "predicted_label": predicted,
            "true_label": fb.true_label, "correct": int(correct),
        })
    return {"correct": correct, "live_accuracy": round(LIVE_ACC._value.get(), 4),
            "window": len(_feedback_window)}
