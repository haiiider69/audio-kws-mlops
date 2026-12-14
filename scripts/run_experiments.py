"""
Run a small, fair experiment grid through the DVC pipeline so that every run is:
  - executed by DVC         (`dvc repro train evaluate promote`, same as production)
  - tracked in MLflow       (parameters, curves, system metrics, test scores)
  - registered in the Model Registry and judged by the promotion gates

All variants use the same budget (20 epochs) so they're comparable with each
other; the 50-epoch baseline (v1, @production) is the champion to beat.

Every variant sets ALL the varied parameters explicitly in params.yaml, so one
experiment's settings never leak into the next. At the end the workspace is
restored to the committed baseline: params.yaml, dvc.lock and the small model
files from git, and models/best_model.pt from a backup copy.

(`dvc exp run` would also version each experiment as a git ref, but it needs the
Google Drive plugin and a git identity inside DVC; plain `dvc repro` avoids both.)

Usage:
    python scripts/run_experiments.py
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

PARAMS = Path("params.yaml")
MODEL = Path("models/best_model.pt")
BACKUP = Path("models/best_model.baseline.bak")

BASE = {"epochs": 20, "augment": "false", "learning_rate": 0.0005,
        "conv1_filters": 32, "conv2_filters": 64, "conv3_filters": 128}

EXPERIMENTS = [
    ("ep20-baseline", {}),
    ("ep20-specaugment", {"augment": "true"}),
    ("ep20-lr1e-3", {"learning_rate": 0.001}),
    ("ep20-small-cnn", {"conv1_filters": 16, "conv2_filters": 32, "conv3_filters": 64}),
]


def set_params(cfg: dict) -> None:
    """Edit values in place (keeps comments/formatting). Keys are unique in params.yaml."""
    text = PARAMS.read_text(encoding="utf-8")
    for key, value in cfg.items():
        text, n = re.subn(rf"^(\s+{key}:\s*)[^\s#]+", rf"\g<1>{value}", text, flags=re.M)
        assert n == 1, f"expected exactly one '{key}:' in params.yaml, found {n}"
    PARAMS.write_text(text, encoding="utf-8")


def run(cmd) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main():
    shutil.copy2(MODEL, BACKUP)
    failures = []
    try:
        for name, overrides in EXPERIMENTS:
            print(f"\n===== experiment {name}: {overrides or 'reference settings'} =====", flush=True)
            set_params({**BASE, **overrides})
            if run(["dvc", "repro", "promote"]) != 0:
                failures.append(name)
    finally:
        # back to the committed baseline (v1 / @production)
        run(["git", "checkout", "--", "params.yaml", "dvc.lock", "models/"])
        shutil.move(BACKUP, MODEL)
        run(["dvc", "status"])
    if failures:
        print("FAILED experiments:", failures)
        sys.exit(1)
    print("ALL EXPERIMENTS DONE")


if __name__ == "__main__":
    main()
