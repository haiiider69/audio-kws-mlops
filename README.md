# Audio Keyword Spotting — MLOps Project

Course: MLOps (Sonia Gharsalli)
Team: Hayder & Khaled

A small, fast-to-train deep learning project (audio keyword spotting on a subset of
Google Speech Commands) used as the backbone for a full MLOps lifecycle: data/model
versioning, experiment tracking, a prediction API, orchestration, CI/CD/CT, and
drift monitoring.

## Why this project

- Tiny dataset (1-second audio clips, a few KB each) → easy to version with DVC.
- Tiny CNN (~50k-150k params) → trains in 2-3 minutes on GPU, ~10-15 min on CPU.
- Lets the team iterate on the *pipeline* quickly instead of waiting on training.
- v1 ships with 8-10 keywords; v2 can add more keywords, noise robustness, streaming
  audio, a wake-word stage, or an edge deployment (Raspberry Pi).

## Repo layout

```
.
├── data/
│   ├── raw/               # downloaded audio clips (not committed — DVC-tracked)
│   └── features/          # extracted log-mel spectrograms (DVC-tracked)
├── models/                 # trained model checkpoints (DVC/MLflow-tracked)
├── src/
│   ├── data/
│   │   └── download_data.py      # pulls Speech Commands subset, builds splits
│   ├── features/
│   │   └── extract_features.py   # waveform -> log-mel spectrogram
│   ├── models/
│   │   ├── model.py               # the small CNN (KeywordCNN)
│   │   ├── train.py               # training loop + MLflow logging
│   │   └── evaluate.py            # test-set evaluation + MLflow logging
│   └── api/
│       └── main.py                # FastAPI inference service
├── orchestration/
│   └── retrain_flow.py             # Prefect flow: ingest -> retrain -> promote
├── tests/
│   ├── test_features.py
│   └── test_model.py
├── dvc.yaml                        # reproducible pipeline (download -> features -> train -> evaluate)
├── params.yaml                      # all tunable parameters in one place
├── Dockerfile.train
├── Dockerfile.infer
└── requirements.txt
```

## Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Init DVC (once)
dvc init
dvc remote add -d storage <your-remote-url>   # S3 / GCS / local path

# 3. Run the full pipeline
dvc repro

# 4. Inspect experiments and the model registry
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Serve the model
uvicorn src.api.main:app --reload
```

## Current status (Hayder's part)

- [x] Repo structure + Git init
- [x] `params.yaml` — all hyperparameters centralized
- [x] `src/data/download_data.py` — downloads Speech Commands, filters to the chosen
      keyword list + "unknown" + "silence", writes train/val/test manifests
- [x] `src/features/extract_features.py` — log-mel spectrogram extraction, DVC stage
- [x] `dvc.yaml` — wires download → features → train → evaluate
- [x] `orchestration/retrain_flow.py` — Prefect flow stub for simulated retraining
- [x] Unit tests for feature extraction (shape, no-NaN) and the model forward pass

## Current status (Khaled's part)

- [x] MLflow Model Registry: `promote` DVC stage with a quality gate (test F1 >= 0.85) and
      champion/challenger check; moves the `audio-kws-cnn@production` alias
- [x] FastAPI serves `@production` from the registry (local checkpoint fallback),
      `/model-info`, `/reload-model`, safe upload handling, request logging for monitoring
- [x] EvidentlyAI data-drift check (`python -m src.monitoring.drift`) wired into the Prefect flow
- [x] GitHub Actions: CI (tests + Docker builds), CD (inference image to GHCR), CT (weekly retrain)
- [ ] Prometheus/Grafana metrics and alerts

## Keywords (v1)

`yes, no, up, down, stop, go, on, off` + `unknown` + `silence` (10 classes)

See `params.yaml` to change this list for v2.
