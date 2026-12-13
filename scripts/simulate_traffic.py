"""
Send realistic traffic to the running API so the monitoring has something to show.

Clips come from the held-out TEST manifest (real Speech Commands audio the
model never trained on). Options:

  --noise X           mix real background noise (running tap, dishes...) into
                      each clip at strength X (0..1)  -> DATA drift: inputs change
  --feedback-rate P   send the true label to /feedback for a fraction P of
                      predictions                     -> live accuracy in Grafana
  --concept-drift     feedback uses SHIFTED meanings ("go" now means "stop",
                      ...): inputs look normal but the correct answer changed
                      -> CONCEPT drift: only visible through live accuracy

Usage (API must be running on :8000):
    python scripts/simulate_traffic.py --n 300                         # normal traffic
    python scripts/simulate_traffic.py --n 300 --noise 0.6             # data drift
    python scripts/simulate_traffic.py --n 300 --concept-drift         # concept drift
"""
import argparse
import io
import random
import sys
import time
from pathlib import Path

import httpx
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_params  # noqa: E402

CONCEPT_SHIFT = {"go": "stop", "stop": "go", "up": "down", "down": "up", "on": "off", "off": "on"}


def noisy_clip(path: str, noise_files: list, level: float, sr: int, rng) -> bytes:
    y, _ = librosa.load(path, sr=sr, mono=True)
    if len(y) > sr:  # long background-noise file ("silence" class): random 1 s window
        start = rng.randint(0, len(y) - sr)
        y = y[start:start + sr]
    y = np.pad(y, (0, max(0, sr - len(y))))[:sr]
    if level > 0 and noise_files:
        n, _ = librosa.load(rng.choice(noise_files), sr=sr, mono=True)
        start = rng.randint(0, len(n) - sr)
        noise = n[start:start + sr]
        # scale noise relative to the speech level
        noise = noise / (np.abs(noise).max() + 1e-9) * np.abs(y).max() * level
        y = np.clip(y + noise, -1, 1)
    buf = io.BytesIO()
    sf.write(buf, y.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--feedback-rate", type=float, default=0.5)
    ap.add_argument("--concept-drift", action="store_true")
    ap.add_argument("--delay", type=float, default=0.05, help="seconds between requests")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    a = ap.parse_args()

    params = load_params()
    sr = params["features"]["sample_rate"]
    rng = random.Random(0)
    test = pd.read_csv(Path(params["data"]["raw_dir"]) / "manifest_test.csv")
    # stratified: same share of every class (incl. silence) as in training, so clean
    # traffic matches the training distribution and only --noise causes drift
    per_class = max(1, a.n // test["label"].nunique())
    test = (test.groupby("label", group_keys=False)
                .apply(lambda g: g.sample(n=per_class, replace=True, random_state=1))
                .sample(frac=1, random_state=1))
    noise_dir = next(Path(params["data"]["raw_dir"]).rglob("_background_noise_"), None)
    noise_files = [str(p) for p in noise_dir.glob("*.wav")] if noise_dir else []

    correct = sent = fb = 0
    with httpx.Client(timeout=30) as client:
        for _, row in test.iterrows():
            data = noisy_clip(row["filepath"], noise_files, a.noise, sr, rng)
            r = client.post(f"{a.api}/predict", files={"file": ("clip.wav", data, "audio/wav")})
            r.raise_for_status()
            pred = r.json()
            sent += 1
            true = CONCEPT_SHIFT.get(row["label"], row["label"]) if a.concept_drift else row["label"]
            correct += pred["label"] == true
            if rng.random() < a.feedback_rate:
                client.post(f"{a.api}/feedback",
                            json={"prediction_id": pred["prediction_id"], "true_label": true})
                fb += 1
            if sent % 50 == 0:
                print(f"{sent}/{a.n} sent, running accuracy {correct / sent:.3f}")
            time.sleep(a.delay)
    print(f"Done: {sent} predictions, {fb} feedback labels, accuracy {correct / sent:.3f}")


if __name__ == "__main__":
    main()
