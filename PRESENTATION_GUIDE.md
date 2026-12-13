# Audio KWS MLOps — Technical Presentation Study Guide

> Everything here comes from reading the code and git history (as of commit `deab6ba`).
> Accuracy numbers come from the commit messages: `models/metrics.json` isn't committed to git.

---

## 0. The jury's 8 points: what to show for each

| # | Point (from the email) | Show this | Explain with |
|---|---|---|---|
| 1 | Overview, goals, architecture | Diagram in section 2 / 11.0 | Sections 1, 2, 11.0 |
| 2 | Code + data versioning | `git log`, `dvc.yaml`, `dvc.lock`, `dvc dag`, `dvc exp show` | Section 4 (DVC) |
| 3 | MLflow experiments | MLflow UI → experiment `audio-kws`: compare runs, curves, parameters, system metrics | Sections 5, 11.1 |
| 4 | Model Registry | MLflow UI → Models → `audio-kws-cnn`: versions, `@production` / `@challenger`, approved/rejected tags, rollback | Section 11.1 |
| 5 | Orchestration UI + error handling | Prefect UI http://127.0.0.1:4200: flow runs, task states, a retried task | Section 11.4 + `orchestration/retrain_flow.py` |
| 6 | CI tests | `pytest -q`, `.github/workflows/ci-cd.yml` (Actions tab once pushed) | Section 11.5 |
| 7 | CD + CT | `ci-cd.yml` publish job, `ct.yml` | Section 11.5 |
| 8 | Monitoring: system + model | Grafana http://127.0.0.1:3000, Prometheus alerts http://127.0.0.1:9090/alerts, Evidently HTML report | Section 11.7 |

---

## 1. The 30-second pitch

We built an **audio keyword spotting** system: a model that hears a 1-second clip and says which of
10 classes it is: `yes, no, up, down, stop, go, on, off`, plus `unknown` (any other word) and
`silence` (background noise).

The model is deliberately **small** (~94k parameters, trains in minutes on CPU). The point of the
project is the **MLOps lifecycle** around it, not the model: reproducible pipelines, data and model
versioning, experiment tracking, serving, orchestration and (planned) CI/CD and drift monitoring.

**Current result:** test accuracy **0.91**, macro-F1 **0.91** (up from 0.48 on the first run).

---

## 2. Architecture at a glance

```
                       params.yaml  (single source of truth for every hyperparameter)
                            │
 ┌──────────────── DVC pipeline (dvc.yaml, run with `dvc repro`) ─────────────────┐
 │                                                                                │
 │  [1] download_data ──► [2] extract_features ──► [3] train ──► [4] evaluate     │
 │   Speech Commands       WAV → log-mel 32×32      KeywordCNN     test acc / F1  │
 │   → manifest_*.csv      → train/val/test.npz     → best_model.pt  confusion mat│
 └────────────────────────────────────────────────────────────────────────────────┘
        │                         │                     │              │
   DVC remote (Google Drive) stores data + model     MLflow logs params, metrics, model
                                                         │
             Prefect flow (orchestration/retrain_flow.py): drift? → re-run DVC stages
                                                         │
             FastAPI (src/api/main.py): POST /predict (WAV) → {label, confidence}
             Docker: Dockerfile.train (runs `dvc repro`) / Dockerfile.infer (runs uvicorn)
```

**Tool → job:**

| Tool | Job in this project | Where |
|---|---|---|
| Git | Code versioning | whole repo |
| DVC | Data + model versioning, reproducible pipeline DAG, caching | `dvc.yaml`, `dvc.lock`, `.dvc/config` |
| Google Drive | DVC remote storage | `.dvc/config` |
| MLflow | Experiment tracking (params, per-epoch metrics, model artifact) | `train.py`, `evaluate.py` |
| Prefect | Orchestration: scheduling, retries, conditional retraining | `orchestration/retrain_flow.py` |
| FastAPI + Uvicorn | Inference REST API | `src/api/main.py` |
| Docker | Reproducible train and inference environments | `Dockerfile.train`, `Dockerfile.infer` |
| pytest | Unit tests | `tests/` |
| EvidentlyAI | Drift monitoring (in `requirements.txt`, **not wired up yet**) | — |

---

## 3. Stage-by-stage deep dive

### Stage 1: Data (`src/data/download_data.py`)

- **Dataset:** Google **Speech Commands v0.02**: about 105k one-second WAV clips at 16 kHz, 35 words
  spoken by thousands of speakers, plus a `_background_noise_` folder (6 long noise recordings:
  white and pink noise, running tap, dishes, exercise bike, a cat).
- Downloaded through `torchaudio.datasets.SPEECHCOMMANDS`.
- **Building the 10 classes:**
  - **8 keywords:** shuffle each word's files and keep up to `samples_per_class = 2500`.
  - **`unknown`:** pool the files of all 27 other words, shuffle, keep 2500. This teaches the model
    to reject words it shouldn't react to.
  - **`silence`:** the 6 background noise files, each listed `2500 // 6 = 416` times → 2496 rows.
    Each row later becomes a *different random 1-second crop* of that long file.
- **Split:** stratified per class, 70 / 15 / 15 with seed 42 → about **17.5k train / 3.75k val / 3.75k test**
  (1750 / 375 / 375 per class).
- **Output:** three CSV manifests (`filepath, label`). These are the DVC outputs of this stage.

### Stage 2: Features (`src/features/extract_features.py`)

For each clip:
1. Load at 16 kHz mono with librosa. **Pad** with zeros if shorter than 1 s; take a **random 1 s
   window** if longer (this is how the long noise files become many "silence" samples).
2. **Mel spectrogram:** `n_fft=512` (32 ms window), `hop_length=512` (no overlap), `n_mels=32`.
   - Time frames = 1 + 16000 // 512 = **32** (librosa centers the frames). So each clip becomes a
     **32 × 32 image** (mel bins × time).
3. **Log scale:** `power_to_db(ref=np.max)` gives values in [-80, 0] dB relative to the clip's
   loudest point. Divided by 80 → roughly **[-1, 0]**. (The code comment says [-1, 1], which isn't
   quite right.)
4. Saved as compressed `train.npz / val.npz / test.npz` (arrays `X` of shape (N, 32, 32) and `y`).

**Why log-mel?** The mel scale matches human pitch perception (finer resolution at low
frequencies, where speech information lives). The log matches how we perceive loudness and
compresses the dynamic range. Together they turn audio classification into **image
classification**, which CNNs are good at.

**Label order** (`LABELS_V1`, used everywhere): `yes no up down stop go on off unknown silence` → indices 0–9.

### Stage 3: Model (`src/models/model.py`): `KeywordCNN`

```
Input (B, 32, 32) → unsqueeze → (B, 1, 32, 32)
Block 1: Conv2d(1→32, 3×3, pad 1) → BatchNorm → ReLU → MaxPool 2   → (B, 32, 16, 16)
Block 2: Conv2d(32→64, 3×3)       → BatchNorm → ReLU → MaxPool 2   → (B, 64, 8, 8)
Block 3: Conv2d(64→128, 3×3)      → BatchNorm → ReLU → GlobalAvgPool → (B, 128)
Dropout(0.3) → Linear(128 → 10) → logits
```

**Parameter count: 94,410** (conv1 320, conv2 18,496, conv3 73,856, BatchNorm 448, linear 1,290).
That matches the 387 KB checkpoint (94k × 4 bytes ≈ 378 KB plus BatchNorm running stats).

Design choices you should be able to defend:
- **BatchNorm:** stabilizes and speeds up training, allows higher learning rates.
- **Global average pooling** instead of flatten + big dense layer: far fewer parameters, less
  overfitting, and it doesn't depend on the input size.
- **Dropout 0.3:** regularization before the classifier.
- `forward()` accepts both (B, 32, 32) and (B, 1, 32, 32). The tests check both.

### Stage 4: Training (`src/models/train.py`)

- **Loss:** CrossEntropy. **Optimizer:** Adam, lr = 5e-4, weight_decay = 1e-4 (L2 regularization).
- **LR schedule:** CosineAnnealingLR over 50 epochs (lr decays smoothly from 5e-4 toward 0).
- **Gradient clipping:** max norm 1.0 (prevents exploding gradient steps).
- **Batch size 64**, CPU by default (falls back to CPU if CUDA was requested but isn't available).
- **Seeds fixed** (torch and numpy, seed 42) for reproducibility.
- **Checkpointing:** saves `models/best_model.pt` whenever **validation accuracy** improves
  (early-stopping-style model selection).
- **SpecAugment-lite** (`SpecAugmentDataset`): masks one random band of 4 mel bins and one band of 4
  time frames per sample. It's applied on the fly, so every epoch sees a different mask. It's
  implemented but **turned off** (`augment: false`).
- **MLflow:** logs every parameter in `params.yaml` plus `n_parameters`, logs per-epoch
  `train_loss / train_acc / val_loss / val_acc / learning_rate`, `best_val_acc`, and the model
  itself (`mlflow.pytorch.log_model` with an input example).

### Stage 5: Evaluation (`src/models/evaluate.py`)

- Loads `best_model.pt` and runs it on the held-out **test** set.
- **Metrics:** accuracy and **macro-F1** (the average of per-class F1, so every class counts equally).
- Writes `models/metrics.json` (a DVC *metric*) and `models/confusion_matrix.png` (a DVC *plot*).
- Logs both to MLflow in a separate run named `evaluate_test_set`.
- Note: the classes are balanced (about 375 each in test), so accuracy and macro-F1 are close (0.91 / 0.91).

---

## 4. The MLOps layer in detail

### DVC: why and how
- `dvc.yaml` defines a **DAG of 4 stages**, each with `cmd`, `deps` (code and input files),
  `params` (sections of `params.yaml`) and `outs`.
- `dvc.lock` records the **MD5 hash** of every dependency, parameter value and output from the
  last run. `dvc repro` reruns **only the stages whose inputs changed**. Change `epochs` and only
  `train` (and downstream) reruns, not the download or feature extraction.
- Large files (audio, `.npz`, `.pt`) are **git-ignored**. Git only stores the small hashes in
  `dvc.lock`, and the actual bytes go to the **Google Drive remote** (`dvc push` / `dvc pull`).
- Result: any git commit plus `dvc pull` gives you **exactly** the data and model of that experiment.
- Commands to know: `dvc repro`, `dvc push`, `dvc pull`, `dvc metrics show`, `dvc params diff`,
  `dvc plots show`, `dvc dag`.

### params.yaml: single source of truth
Every tunable lives in one file, grouped by stage (`data`, `features`, `model`, `train`, `evaluate`).
DVC tracks each stage's section, and MLflow logs all of them. Every experiment in our history is
mostly a `params.yaml` diff.

### MLflow
- Experiment name: `audio-kws`. Run `mlflow ui` and compare runs side by side (learning curves,
  parameters).
- **Planned:** the Model Registry, to promote a run to "Production" when it passes a threshold
  (the code suggests `best_val_acc > 0.85`), and have the API load from the registry.

### Prefect (`orchestration/retrain_flow.py`)
Flow `audio-kws-retrain-flow`:
1. `simulate_new_production_data()` is a placeholder (2 retries, 30 s apart).
2. `check_drift_placeholder()` is a stub that always returns `True`. It's meant to become an
   EvidentlyAI check.
3. If drift: `dvc repro extract_features` → `train` → `evaluate` (each wrapped in a Prefect task with retries).

**Key design point:** Prefect **calls DVC** instead of duplicating pipeline logic. DVC stays the
single definition of *how* to run the pipeline, and Prefect adds *when* (cron, e.g. nightly at 2 am),
retries and observability.

### FastAPI (`src/api/main.py`)
- `GET /health` → `{"status": "ok"}` (for liveness probes).
- `POST /predict` (multipart WAV upload) → `{"label": "yes", "confidence": 0.97}`.
- The model is loaded **lazily** on the first request and then cached in a global.
- **No training/serving skew:** the API calls the *same* `load_fixed_length_waveform` and
  `extract_log_mel` functions used to build the training features. This is a good point to
  highlight in the talk.

### Docker
- `Dockerfile.train`: python:3.11-slim plus libsndfile, installs requirements, runs `dvc repro`.
- `Dockerfile.infer`: same base, copies `src/`, `params.yaml`, `models/`, exposes port 8000 and
  runs uvicorn. You must `dvc pull` before building, because `models/*.pt` isn't in git.

### Tests (`tests/`)
- Features: output shape (32 mel bins, 2-D), no NaN or Inf, an all-zero (silent) input doesn't break.
- Model: forward-pass output shape (4, 10) with and without the channel dimension, and the
  parameter count stays under 200k (enforces the "small model" constraint).
- Run with `pytest`.

---

## 5. Experiment history: the story of 0.48 → 0.91

| Commit | Change | Test acc | Macro-F1 |
|---|---|---|---|
| `e0d166f` | First end-to-end run (16/32 filters, 2 conv blocks, 15 epochs, lr 1e-3) | 0.48 | 0.46 |
| `daee6ea` | **Fix silence imbalance** + seed feature extraction | 0.55 | 0.54 |
| `d11e114` | Filters doubled (32/64), lr 5e-4, 30 epochs, grad clipping, StepLR | 0.62 | 0.62 |
| `b5b7761` | 50 epochs + **cosine annealing** | 0.66 | 0.65 |
| `deab6ba` | **Third conv block** (128 filters) | **0.91** | **0.91** |

**Why each step helped:**
1. **Silence fix:** originally each of the 6 noise files was listed **once**, so `silence` had
   only about 6 samples against 2500 for every other class. That's a severe class imbalance. Repeating each
   file 416× with a different random crop each time balanced the class. Seeding numpy made those
   crops reproducible.
2. **Capacity + optimization:** more filters means more features. A lower learning rate and
   gradient clipping make training more stable.
3. **Cosine schedule + more epochs:** a large learning rate early to explore, a small one late to
   fine-tune and converge.
4. **Third block, the big jump (+25 points).** The key is the **receptive field**:
   - The old model had only one pooling step before global average pooling, so each final
     feature saw just an **8×8 patch** of the 32×32 spectrogram. GAP then averages over all
     positions, which throws away *where* things happened. The model was essentially a "bag of
     local patches" and couldn't tell the **temporal order** of sounds (e.g. "go" vs "no", "up" vs "off").
   - With the extra pool and conv layer, the receptive field grows to **18×18** (more than half the
     clip), so each feature captures a whole phoneme sequence *before* averaging. The extra depth also
     adds more abstract features (edges → formant patterns → word parts).

This history shows the MLOps loop at work: **change `params.yaml`/code → `dvc repro` → compare in
MLflow → commit code + `dvc.lock`**. Each commit is a reproducible experiment.

---

## 6. Numbers cheat sheet

| Item | Value |
|---|---|
| Classes | 10 (8 keywords + unknown + silence) |
| Clip | 1 s, 16 kHz → 16,000 samples |
| Feature | log-mel, 32 mel × 32 frames, scaled to [-1, 0] |
| FFT / hop | 512 / 512 (32 ms windows, no overlap) |
| Samples per class | 2,500 cap (~25k total) |
| Split | 70 / 15 / 15 → ~17.5k / 3.75k / 3.75k |
| Model params | 94,410 (~387 KB checkpoint) |
| Optimizer | Adam, lr 5e-4, wd 1e-4, cosine over 50 epochs, clip 1.0 |
| Batch | 64 |
| Result | test accuracy 0.91, macro-F1 0.91 |
| Seed | 42 everywhere |

---

## 7. Who did what

**Hayder:** repo scaffold, `params.yaml`, data and feature stages, CNN, training and evaluation,
DVC pipeline with the Google Drive remote, Prefect flow skeleton, FastAPI stub, Dockerfiles,
first unit tests, and the 5 experiments that took accuracy from 0.48 to 0.91.

**Khaled (branch `khaled/registry-api-ci-drift`):** Model Registry and promotion, the API serving
the production model, EvidentlyAI drift monitoring wired into Prefect, GitHub Actions CI/CD/CT,
plus fixes to several weaknesses from section 8. **Section 11 explains all of it.**

**Still not done:** Prometheus/Grafana dashboards and alerts (the next step, see 11.6).

---

## 11. Khaled's part, explained

### 11.0 The big picture: the loop is now closed

```
         ┌──────────── DVC pipeline ────────────┐
 data ──►│ features → train → evaluate → PROMOTE │──► MLflow Registry: audio-kws-cnn@production
         └──────────────────────────────────────┘                      │
              ▲                                                         ▼ loads
              │ retrain (Prefect)                               FastAPI /predict
              │                                                         │ logs request features
        drift? ◄──── EvidentlyAI: compare requests vs training ◄────────┘
```

Before this work, the pipeline ended at "a `.pt` file on disk". Now there is a full lifecycle:
**train → gate → deploy → monitor → retrain**, with CI checking every change.

### 11.1 Model Registry and promotion (`src/models/promote.py`, new DVC stage `promote`)

**What the registry is:** a catalogue of model versions. `audio-kws-cnn` v1, v2, v3… Each version
points back to the MLflow run that produced it (parameters, curves, test metrics). An **alias**
(`production`) is a movable pointer to one version.

**The promotion decision (two gates):**
1. **Quality gate:** test macro-F1 must be ≥ `promote.min_test_f1` (0.85).
2. **Champion/challenger:** if a production model already exists, the new one must have a
   *strictly higher* test F1. So a retrain can never make production worse.

**Every evaluated model is registered** as a new version, so the registry keeps the full history
of candidates, not just the winners. Each version gets:
- tags: `test_f1_macro`, `test_accuracy`, `status` = `approved` / `rejected`, `decision_reason`
- a description with the reason, readable in the MLflow UI
- the **`@challenger`** alias, which always points at the newest candidate
- the **`@production`** alias, which moves to it **only if both gates pass**

The decision is also written to `models/promotion.json` (a DVC output).

**The registry tonight (MLflow UI → Models → `audio-kws-cnn`):**

| Version | Run | Test F1 | Decision |
|---|---|---|---|
| v1 | baseline, 50 epochs, lr 5e-4 | 0.9066 | approved (first model) → `@production` |
| v2 | Prefect drift-triggered retrain (same data and seed) | 0.9066 | rejected: doesn't beat production |
| v3 | 20 epochs | 0.8760 | rejected: doesn't beat production |
| v4 | 20 epochs + SpecAugment | 0.7815 | rejected: **below quality gate** |
| **v5** | **20 epochs, lr 1e-3** | **0.9069** | **approved → `@production`** |
| v6 | small CNN (16-32-64), 20 epochs | 0.8053 | rejected: below quality gate (`@challenger`) |

**What the experiments teach (be ready to discuss):**
- **SpecAugment hurt at 20 epochs** (0.78 vs 0.88). Augmentation makes the task harder, so it usually
  needs *more* epochs to pay off. A fair test would be 50+ epochs.
- **Small CNN (≈24k parameters) is clearly worse** (0.81): capacity matters, the same lesson as
  Hayder's third conv block.
- **Higher learning rate converged faster:** at 20 epochs it matched the 50-epoch baseline.
- **v5 beat v1 by only 0.0003 F1, which is within noise.** Honest critique of our own gate: it should
  require a **minimum margin** (e.g. +0.005) or a statistical test, otherwise production churns on noise.
- The committed DVC pipeline still describes the 50-epoch baseline (`dvc metrics show` → 0.907).
  **The registry, not git, decides what's served.** That's normal: git versions the *recipe*,
  the registry versions the *deployed artifact*.

**Rollback:** `python -m src.models.promote --rollback 1` moves `@production` back to version 1,
then `POST /reload-model` makes the API serve it. No retraining and no redeploy.

**Why aliases and not "Staging/Production" stages?** MLflow 2.9+ deprecated stages in favour of
aliases. They're more flexible (any name, like `champion` or `canary`), and **rollback is one
command**: point the alias back at the previous version.

**Why use test F1 and not validation accuracy?** Validation accuracy was already used to pick the
best epoch, so it's slightly biased. The test set is never used for any decision during training.
Macro-F1 punishes a model that's bad on one class.

**Supporting fixes:**
- `train.py` now logs the **best** checkpoint to MLflow, not the last epoch's weights. Before, the
  registered model wouldn't have been the evaluated one.
- `train.py` writes the MLflow run ID to `models/train_run.json`, and `evaluate.py` logs test
  metrics **into the same run**. One run now holds everything about a model.
- The MLflow store is a local **SQLite** file (`mlflow.db`), because the plain `./mlruns` folder
  store has no registry. The `MLFLOW_TRACKING_URI` environment variable overrides it, e.g. with a
  shared MLflow server.

### 11.2 The API serves the production model (`src/api/main.py`)

- On the first request it loads `models:/audio-kws-cnn@production` from the registry. If the
  registry isn't reachable (e.g. a Docker container with no MLflow server), it **falls back** to
  `models/best_model.pt`. `/model-info` shows which source and version is being served.
- `POST /reload-model`: hot-swaps to the newly promoted model **without restarting the server**.
  The retrain flow calls it after a promotion.
- `/predict` now also returns `model_version`, so every prediction is traceable to a model.
- **Security and robustness fixes:**
  - The upload goes to a server-chosen temp file (`tempfile.mkstemp`), never to a path built from
    the user's filename (that was a path traversal risk), and it's always deleted.
  - Empty or undecodable files return **HTTP 400** instead of crashing.
  - Clips longer than 1 s use the **centre** second instead of a random one, so predictions are
    deterministic.
- **Every prediction appends a row to `data/production/requests.csv`** with the input's feature
  summary, the predicted label and the confidence. That's the raw material for drift monitoring.

### 11.3 Drift monitoring with EvidentlyAI (`src/monitoring/drift.py`)

**The problem:** in production we have **no labels**, so we can't measure accuracy. But if the
**inputs** change (new microphone, noisy room, different accents), accuracy will silently drop.
So we monitor the input distribution: **data drift**.

**How:**
1. Each spectrogram is summarised as **34 numbers**: the mean energy of each of the 32 mel bands,
   plus the clip's overall energy mean and std. That turns images into a table Evidently can test.
2. **Reference** = 2000 random training clips. **Current** = API requests from the log, or a
   simulated batch.
3. Evidently's `DataDriftPreset` measures, for each column, the **normalized Wasserstein distance**
   between reference and current: how far the distribution moved, in units of the reference's
   standard deviation. A column has drifted if the distance is > **0.1**.
   - **Why effect size and not a p-value (KS test)?** We tried KS first, and *clean* traffic was
     flagged as drift: a sample with 6% silence instead of 10% shifted all bands slightly, and
     with enough samples **any** tiny difference becomes "statistically significant". In production
     you care about *how big* the shift is, not whether it's detectable.
4. **Dataset drift** = at least 50% of the columns drifted (`monitoring.drift_share`).
5. Output: `reports/drift_report.html` (interactive charts per feature, for humans) and
   `reports/drift_summary.json` (for the pipeline).
6. If there are fewer than 50 requests, the check is skipped: too few samples to trust.

**Simulating drift (for the demo), measured tonight on real test clips through the API:**

| Traffic (`scripts/simulate_traffic.py`) | Live accuracy | Drifted features | Verdict |
|---|---|---|---|
| clean (`--noise 0`) | 0.905 | 3% | No drift |
| background noise `--noise 0.15` | 0.705 | 100% | **Drift** |
| `--noise 0.3` | 0.440 | 100% | **Drift** |
| concept drift (`--concept-drift`) | **0.34** | 6% | **No data drift**, but the accuracy check says *degraded* |

The last row is the key insight: **concept drift is invisible to data-drift monitoring.** The
inputs are unchanged and only the meaning changed, so only labels (`/feedback`) catch it.

The noise is real background noise (running tap, dishes…) mixed into the audio. There's also a
feature-space simulation for quick checks: `python -m src.monitoring.drift --source simulate --noise 0.5`.

### 11.4 Continuous training with Prefect (`orchestration/retrain_flow.py`)

**Flow:** `check_drift` (Evidently, data drift) + `check_model_quality` (live accuracy, concept
drift) → if either triggers: `fetch_production_data` → `dvc repro train`, `evaluate`, `promote` →
read the decision → if promoted, `reload_api`.

**Prefect UI** (`prefect server start` → http://127.0.0.1:4200): every flow run and task run with
its state (Completed / Failed / Retrying), logs, duration and parameters. `--serve` registers a
**deployment** with a cron schedule (nightly 02:00), visible under Deployments.

**Error handling and recovery: point to these lines in the code:**

| Mechanism | Where | Why |
|---|---|---|
| **Retries with exponential backoff + jitter** | `fetch_production_data`: `retries=3`, `exponential_backoff(backoff_factor=2)`, `retry_jitter_factor=0.5` | Transient failures (network, storage) heal themselves. Backoff avoids hammering a struggling service, and jitter avoids many clients retrying at the same moment. |
| **Retries on DVC stages** | `run_dvc_stage`: `retries=2`, backoff | A flaky stage gets another chance. |
| **Timeouts** | `timeout_seconds=` on every task | A hung stage *fails* instead of blocking the pipeline forever. |
| **Fail fast on the critical path** | train → evaluate → promote | If a stage still fails after its retries, the flow stops, so there's never a half-promoted model. |
| **Tolerate non-critical failures** | `reload_api(..., return_state=True)` + `state.is_failed()` | If the API is down, the flow logs a warning and still *succeeds*. The model is already safe in the registry. |
| **State hooks / alerting** | `on_failure=[on_flow_failure]`, `on_completion=[...]` | Every failure writes an alert to `reports/alerts.log` (would be Slack or email in production). |
| **Error output captured** | `run_dvc_stage` logs DVC's stdout/stderr into the Prefect logs | You can debug from the UI without logging into the machine. |

**Live demo of a retry:** `--simulate-failure` makes `fetch_production_data` fail on its first 2
attempts ("storage unreachable"). In the UI you'll see **Retrying → Retrying → Completed**, and the
flow finishes normally.

**What actually happened tonight (flow run `zircon-donkey` in the Prefect UI):** drift detected →
`fetch_production_data` failed twice ("storage unreachable", simulated) and **succeeded on
attempt 3** after 3 s and 5 s backoff → train (12 min) → evaluate → promote → **v2 registered
but rejected**: "test F1 0.9066 does not beat the current production model (0.9066)".

**Interesting behaviour to mention:** with no new labelled data and fixed seeds, the retrain
reproduces the *same* model (identical F1), and the champion/challenger gate **refuses to promote it**. That's
correct: retraining alone doesn't fix drift, **new data from the drifted distribution** does.
The `simulate_new_production_data` task marks where that data would come in (e.g. from a labelling tool).

### 11.5 CI/CD/CT with GitHub Actions (`.github/workflows/`)

**`ci-cd.yml`:**
- **CI**, on every push and PR: install deps (CPU PyTorch), `dvc dag` (checks the pipeline file is
  valid), `pytest` (25 tests), then build **both** Docker images.
- **CD**, on `main` only, after CI passes: build and push the inference image to **GitHub
  Container Registry**, tagged `latest` and with the commit SHA (an immutable, traceable version).

**`ct.yml`:** **continuous training**, weekly (Monday 02:00) or by hand: `dvc pull` the data from
Google Drive (needs a service-account secret, `GDRIVE_CREDENTIALS_DATA`), run the Prefect flow,
and upload the drift report and promotion decision as artifacts.

**CI vs CD vs CT:** CI checks the *code*, CD ships the *service*, CT refreshes the *model*. ML needs
all three because a model can go stale even when the code doesn't change.

**Tests added:** promotion logic (6 tests), drift (6: summary shape, the noise simulation, *no*
drift on the same distribution, drift on noisy data, the request log), API (7: health, predict,
determinism, bad input → 400, malicious filename, `/feedback`, `/metrics`).

### 11.6 Honest limitations of this part (good for the Q&A)

- **Alerts are only visible in the Prometheus UI.** There's no Alertmanager sending Slack or email
  yet. The rules exist and change state, but nobody gets notified.
- **Live accuracy depends on feedback.** In real life only some users correct predictions, so the
  signal is delayed and biased toward people who bother to correct.
- **The registry is local** (SQLite). In CI each runner starts empty. A real deployment would run
  a shared MLflow server, and the code already supports it through `MLFLOW_TRACKING_URI`.
- **The CT workflow can't run** until someone adds the Google Drive service-account secret.
- **CD publishes an image but doesn't deploy it anywhere.** There's no server or cluster in this
  project. The next step would be a deploy job (e.g. to a VM or Kubernetes).
- **Drift is input drift only.** We can't detect *concept* drift (same inputs, different meaning)
  without labels. Prediction confidence is logged, so a drop in average confidence would be a
  useful extra signal.
- **Dependency pinning lesson:** the original `requirements.txt` pinned direct dependencies only.
  Tonight three *transitive* ones had moved on and broke things (`setuptools`→MLflow,
  `griffe`→Prefect, `pathspec`→DVC). They're pinned now. A full lockfile (`pip-compile` / `uv lock`)
  is the proper fix.

---

### 11.7 Monitoring: system level and model level (point 8 of the email)

**Architecture:** the API exposes **`/metrics`** in the Prometheus text format. **Prometheus** scrapes
it every 5 s and evaluates **alert rules**. **Grafana** reads Prometheus and shows the dashboard
"Audio KWS — System & Model Monitoring". Prometheus and Grafana run in Docker
(`monitoring/docker-compose.yml`), and the dashboard and data source are **provisioned as code**
(`monitoring/grafana/`), so nobody clicks them together by hand.

**System-level metrics (resources, performance):**

| Metric | Type | Meaning |
|---|---|---|
| `kws_http_requests_total{endpoint,status}` | Counter | Request rate, and error rate via `status=~"5.."` |
| `kws_http_request_duration_seconds` | Histogram | Latency → p50 / p95 with `histogram_quantile` |
| `kws_process_cpu_percent`, `kws_process_memory_bytes` | Gauge | API process resources |
| `kws_host_cpu_percent`, `kws_host_memory_percent` | Gauge | Machine resources |
| MLflow **system metrics** (training) | per run | CPU / RAM / disk during each training run (MLflow UI → run → System metrics) |

**Model-level metrics (prediction quality, data and concept drift):**

| Metric | Meaning |
|---|---|
| `kws_predictions_total{label}` | Distribution of predicted classes. A sudden shift (e.g. everything becomes `unknown`) is a red flag. |
| `kws_prediction_confidence` (histogram) | Model certainty. Falling confidence is an early warning that needs no labels. |
| `kws_data_drift_detected`, `kws_data_drift_share` | Result of the last Evidently check (data drift). |
| `kws_live_accuracy` vs `kws_baseline_test_accuracy` | Accuracy on recent `/feedback` labels vs the offline test accuracy (**concept drift**). |
| `kws_model_version` | Which registry version is serving. Visible when a promotion or rollback happens. |

**Data drift vs concept drift (they'll ask):**
- **Data drift** = the *inputs* change (P(X)). Example: users in a noisy café. We detect it **without
  labels** by comparing feature distributions (Evidently).
- **Concept drift** = the *relationship* input → correct answer changes (P(Y|X)). Example: the
  product redefines which word means what. The inputs look identical, so only **labels** reveal it,
  through `/feedback` → live accuracy.
- The traffic simulator demonstrates both: `--noise 0.6` (data drift: drift panel goes red, confidence
  drops) and `--concept-drift` (inputs look normal, but live accuracy collapses and the
  `ConceptDriftAccuracyDrop` alert fires).

**Alert rules (`monitoring/alert_rules.yml`):** `ApiDown`, `HighLatencyP95` (> 500 ms),
`HighErrorRate` (> 5%), `DataDriftDetected`, `LowConfidence` (< 0.6), `ConceptDriftAccuracyDrop`
(live accuracy more than 10 points below test accuracy).

**Why Counter / Gauge / Histogram?** A *counter* only goes up (you take its `rate()`). A *gauge* goes
up and down (CPU, accuracy). A *histogram* counts observations in buckets, so you can compute
percentiles (latency, confidence).

---

## 8. Known weaknesses: know these before someone asks

Good to raise yourself in a "limitations / next steps" slide. It shows you understand the system.

1. **Speaker leakage, so 0.91 is probably optimistic.** The split is random per clip, but Speech
   Commands ships official `validation_list.txt` / `testing_list.txt` files split **by speaker** (the
   speaker ID is the hash in each filename). The same person can be in train and test.
   *Fix:* use the official lists or group the split by speaker hash.
2. **Silence leakage:** all 6 noise files appear in train, val **and** test (different crops of the
   same recording). Silence scores are inflated.
3. **Per-clip normalization** (`ref=np.max`) removes absolute loudness. Quiet noise gets scaled up to look
   as "loud" as speech, which makes silence vs speech harder in real use.
4. ✅ *Fixed by Khaled.* **`dvc.yaml` evaluate stage bug:** the `deps:` key is missing, so its dependency lines were folded into
   the `cmd` string (you can see this in `dvc.lock`). DVC doesn't track evaluate's real
   dependencies. *Fix:* add `deps:` back.
5. ✅ *Fixed.* **MLflow logs the last-epoch model, but `best_model.pt` is the best-validation epoch.** The artifact
   in MLflow isn't the one being evaluated or served.
6. ✅ *Fixed.* **Training and evaluation are separate MLflow runs**, so test metrics aren't attached to the run
   that produced the model.
7. ✅ *Fixed.* **`download_data.py` indentation:** the `silence` block is nested inside the `unknown` block.
   Setting `include_silence: false` would crash with a `NameError` (`bg_dir` undefined).
8. ✅ *Fixed.* **API hardening:** it writes the uploaded file to `/tmp/<user filename>` (path traversal risk, and
   it doesn't exist on Windows), never deletes it, and doesn't validate the file type. Long
   uploads get a *random* 1 s crop, so predictions are non-deterministic.
9. ✅ *Mostly fixed* (labels now come from `src/config.py:get_labels`). **Label list duplicated** in `extract_features.py` and `evaluate.py` instead of being derived from
   `params.yaml`. Changing keywords for v2 means editing code in several places.
10. **`Dockerfile.infer`** installs the full requirements (DVC, Prefect, MLflow…), so the image is heavy.
11. Test accuracy is **one number on one seed**, with no confidence interval or per-class breakdown in the metrics file.

---

## 9. Live demo script

### Before the presentation (10 minutes before), in 4 PowerShell windows at the repo root

0. **Reset the demo data** (tonight's test traffic is still logged, including the concept-drift run):
   `Remove-Item data\production\*, reports\* -ErrorAction SilentlyContinue`
1. **Monitoring stack:** start Docker Desktop, then `docker compose -f monitoring/docker-compose.yml up -d`
2. **MLflow UI:** `.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://127.0.0.1:5000
3. **Prefect UI:** `.venv\Scripts\prefect server start` → http://127.0.0.1:4200
4. **API:** `.venv\Scripts\python -m uvicorn src.api.main:app --port 8000` → http://127.0.0.1:8000/docs

Open these tabs in the browser: MLflow, Prefect, Grafana (http://127.0.0.1:3000, dashboard
"Audio KWS — System & Model Monitoring"), Prometheus alerts (http://127.0.0.1:9090/alerts) and the API docs.

### During the presentation, following the jury's 8 points

In a 5th PowerShell window, run `.venv\Scripts\activate` first.

**2 · Versioning**
- `git log --oneline`: each commit is an experiment or a feature
- `dvc dag`: the 5-stage pipeline
- `dvc exp show --only-changed`: experiments with their parameters and metrics, versioned by DVC
- Explain `dvc.lock` (hashes) and `dvc push` / `dvc pull` (Google Drive)

**3 · MLflow experiments:** MLflow UI → experiment `audio-kws`
- Select the runs → **Compare**: parameters side by side, `val_acc` curves overlaid
- Open the baseline run: parameters, per-epoch metrics, per-class test F1, confusion matrix artifact
- Open an experiment run → **System metrics** tab: CPU and RAM during training

**4 · Model Registry:** MLflow UI → **Models** → `audio-kws-cnn`
- Versions v1–v6, each with `status` approved/rejected and `decision_reason` tags (table in 11.1)
- `@production` on v5 (the best), `@challenger` on v6 (the newest)
- Rollback demo: `python -m src.models.promote --rollback 1`, then `curl.exe -X POST http://127.0.0.1:8000/reload-model`

**5 · Orchestration:** Prefect UI → **Flow Runs**
- Open the run where `fetch_production_data` shows **3 attempts** (failed, failed, completed): retries with backoff
- Show the task graph, the logs (drift summary, DVC output) and the promotion decision
- Walk through the error-handling table in section 11.4 in `orchestration/retrain_flow.py`
- Optional live run (no retraining, takes seconds): `python orchestration/retrain_flow.py --source simulate --noise 0` → "no drift, skip retrain"

**6 · CI:** `pytest -q` (25 tests), then show `.github/workflows/ci-cd.yml` (and the Actions tab, if pushed)

**7 · CD/CT:** the `publish` job in `ci-cd.yml` (GHCR image tagged with the commit SHA), `ct.yml` (weekly cron → Prefect flow)

**8 · Monitoring:** Grafana dashboard open on screen, then in the 5th window:
- `python scripts/simulate_traffic.py --n 200`: normal traffic. Request rate and latency move, live accuracy is about 0.9.
- `python -m src.monitoring.drift --source api`: Evidently on real API traffic, then open `reports/drift_report.html`
- `python scripts/simulate_traffic.py --n 200 --noise 0.2`: **data drift**. Confidence drops; rerun the drift check and the panel turns red.
- `python scripts/simulate_traffic.py --n 200 --concept-drift`: **concept drift**. Inputs look normal, but live accuracy collapses and `ConceptDriftAccuracyDrop` fires in Prometheus → Alerts.

**Have these numbers ready:** baseline test accuracy 0.907, macro-F1 0.907 (production v5: 0.9069), 94,410 parameters,
17,498 / 3,749 / 3,749 split, worst class `unknown` (F1 0.82), best class `silence` (F1 0.99).

---

## 10. Likely questions and short answers

- **Why a CNN on spectrograms and not an RNN or Transformer?** It's small, fast and a strong
  baseline. 1 s clips are fixed-size, so they fit naturally as images. Real on-device KWS also uses small CNNs.
- **Why macro-F1?** It weights every class equally, so a model can't hide poor performance on
  one class (as happened with `silence` early on).
- **Why both `unknown` and `silence`?** In real use most audio is *not* a keyword. Without them,
  the model would be forced to output a keyword for everything (false triggers).
- **What does DVC give you that Git doesn't?** Versioning of large binary files through hashes plus a
  remote, and a cached, dependency-aware pipeline (`dvc repro` only reruns what changed).
- **DVC vs MLflow, isn't that redundant?** No. DVC handles *reproducibility* (data, pipeline,
  artifact lineage). MLflow handles *experiment comparison* and (planned) model *lifecycle*
  through the registry.
- **Why Prefect if DVC already runs the pipeline?** DVC defines *what* to run. Prefect adds *when*
  (schedules, triggers), retries, logging and a UI.
- **How is the model reproducible?** Fixed seeds, all parameters pinned in `params.yaml`, pinned
  library versions in `requirements.txt`, data hashes in `dvc.lock`, and Docker for the environment.
- **Why did the third conv block help so much?** The receptive field went from 8×8 to 18×18 before
  global average pooling, so the model can see temporal order (see section 5).
- **Why is SpecAugment off?** It's implemented. It wasn't the bottleneck (the model was
  *underfitting* because of architecture). It's the natural next experiment now that capacity is fixed.
- **How would you deploy to an edge device?** Export to ONNX or TorchScript, then quantize to int8.
  94k parameters is under 100 KB in int8, small enough for a Raspberry Pi or a microcontroller.
