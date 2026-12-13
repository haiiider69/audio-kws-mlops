"""
Shared helpers so every stage reads params.yaml, the label list and the
MLflow tracking location the same way.
"""
import os

import yaml


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_labels(params: dict) -> list:
    """Class names in index order, derived from params.yaml.

    Order is: keywords (as listed) + "unknown" + "silence". With the v1 params
    this is exactly yes, no, up, down, stop, go, on, off, unknown, silence.
    """
    labels = list(params["data"]["keywords"])
    if params["data"].get("include_unknown", False):
        labels.append("unknown")
    if params["data"].get("include_silence", False):
        labels.append("silence")
    return labels


def setup_mlflow(params: dict) -> str:
    """Point MLflow at the tracking store.

    The MLFLOW_TRACKING_URI environment variable wins (e.g. a shared MLflow
    server in CI or production); otherwise use params.yaml (a local SQLite
    file, which is what makes the Model Registry available locally; the
    plain ./mlruns file store has no registry).
    """
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(uri)
    return uri
