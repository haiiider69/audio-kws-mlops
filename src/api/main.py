"""
Inference API (Khaled's part — this is a minimal stub to unblock Docker/CI
work; wire it to the MLflow Registry's latest "Production" model).

Usage:
    uvicorn src.api.main:app --reload
"""
from pathlib import Path

import numpy as np
import torch
import yaml
from fastapi import FastAPI, File, UploadFile

from src.features.extract_features import extract_log_mel, load_fixed_length_waveform, LABELS_V1
from src.models.model import build_model

app = FastAPI(title="Audio Keyword Spotting API")

with open("params.yaml") as f:
    PARAMS = yaml.safe_load(f)

_model = None


def get_model():
    global _model
    if _model is None:
        _model = build_model(PARAMS)
        ckpt = Path(PARAMS["train"]["checkpoint_dir"]) / "best_model.pt"
        _model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        _model.eval()
        # TODO (Khaled): load from MLflow Model Registry "Production" stage
        # instead of a local checkpoint once the registry is wired up.
    return _model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    tmp_path = Path("/tmp") / file.filename
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    waveform = load_fixed_length_waveform(
        str(tmp_path),
        PARAMS["features"]["sample_rate"],
        PARAMS["features"]["clip_duration_sec"],
    )
    log_mel = extract_log_mel(waveform, PARAMS)
    x = torch.from_numpy(log_mel).unsqueeze(0)  # add batch dim

    model = get_model()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        pred_idx = int(probs.argmax())

    return {
        "label": LABELS_V1[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
    }
