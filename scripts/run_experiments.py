"""
Run a small, fair experiment grid through DVC so that every run is:
  - versioned by DVC        (`dvc exp show` lists params + metrics per experiment)
  - tracked in MLflow       (parameters, curves, system metrics, test scores)
  - registered in the Model Registry and judged by the promotion gates

All variants use the same budget (20 epochs) so they're comparable with each
other; the 50-epoch baseline (v1, @production) is the champion to beat.

Every variant sets ALL the varied parameters explicitly, so one experiment's
settings never leak into the next. At the end the workspace is restored to
the committed baseline (params, dvc.lock, metrics) and `dvc checkout`
restores the baseline model files from the DVC cache.

Usage:
    python scripts/run_experiments.py
    dvc exp show --only-changed
"""
import subprocess
import sys

BASE = {
    "train.epochs": 20,
    "train.augment": "false",
    "train.learning_rate": 0.0005,
    "model.conv1_filters": 32,
    "model.conv2_filters": 64,
    "model.conv3_filters": 128,
}

EXPERIMENTS = [
    ("ep20-baseline", {}),
    ("ep20-specaugment", {"train.augment": "true"}),
    ("ep20-lr1e-3", {"train.learning_rate": 0.001}),
    ("ep20-small-cnn", {"model.conv1_filters": 16, "model.conv2_filters": 32,
                        "model.conv3_filters": 64}),
]


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main():
    failures = []
    for name, overrides in EXPERIMENTS:
        cfg = {**BASE, **overrides}
        cmd = ["dvc", "exp", "run", "-n", name, "--force"]
        for k, v in cfg.items():
            cmd += ["-S", f"{k}={v}"]
        if run(cmd) != 0:
            failures.append(name)

    # back to the committed baseline (v1 / @production)
    run(["git", "checkout", "--", "params.yaml", "dvc.lock", "models/"])
    run(["dvc", "checkout", "--force"])
    run(["dvc", "exp", "show", "--only-changed", "--no-pager"])
    if failures:
        print("FAILED experiments:", failures)
        sys.exit(1)
    print("ALL EXPERIMENTS DONE")


if __name__ == "__main__":
    main()
