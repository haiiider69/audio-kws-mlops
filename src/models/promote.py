"""
Stage 5 of the pipeline: decide whether the freshly trained model goes to
production, using the MLflow Model Registry.

Two gates, both configured in params.yaml (`promote:` section):
  1. Quality gate     - test macro-F1 must be >= min_test_f1.
  2. Champion/challenger - if a model already holds the "production" alias,
                           the new one (challenger) must beat it (champion).

EVERY evaluated model is registered as a new version of `audio-kws-cnn`
(so the registry keeps the full history of candidates) and tagged with its
scores and the decision. Two aliases:
  @challenger  -> always the newest candidate
  @production  -> moved only when both gates pass
The API always serves `models:/audio-kws-cnn@production`, so promotion =
deployment of the new weights, and rollback = pointing the alias back at an
older version (see `python -m src.models.promote --rollback <version>`).

(MLflow 2.9+ recommends aliases over the older "Staging/Production"
stages; an alias is a movable named pointer to one model version.)

Usage:
    python -m src.models.promote
"""
import json
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import load_params, setup_mlflow


def should_promote(new_f1: float, current_f1, min_f1: float,
                   require_improvement: bool) -> tuple:
    """Pure decision logic (unit-tested). Returns (promote?, reason)."""
    if new_f1 < min_f1:
        return False, f"test F1 {new_f1:.4f} is below the quality gate {min_f1:.2f}"
    if current_f1 is None:
        return True, f"test F1 {new_f1:.4f} passes the gate and there is no production model yet"
    if require_improvement and new_f1 <= current_f1:
        return False, (f"test F1 {new_f1:.4f} does not beat the current production "
                       f"model ({current_f1:.4f})")
    return True, f"test F1 {new_f1:.4f} beats the current production model ({current_f1:.4f})"


def get_current_production(client: MlflowClient, name: str, alias: str):
    """Returns (version, test_f1) of the model holding the alias, or (None, None)."""
    try:
        mv = client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None, None  # registered model or alias doesn't exist yet
    f1 = client.get_run(mv.run_id).data.metrics.get("test_f1_macro")
    return mv.version, f1


def rollback(version: str) -> None:
    """Point @production back at an older version (instant rollback)."""
    params = load_params()
    setup_mlflow(params)
    name = params["mlflow"]["registered_model_name"]
    alias = params["mlflow"]["production_alias"]
    client = MlflowClient()
    client.get_model_version(name, version)  # fails loudly if it doesn't exist
    client.set_registered_model_alias(name, alias, version)
    print(f"ROLLBACK: {name}@{alias} now points to version {version}. "
          f"Call POST /reload-model on the API to serve it.")


def main():
    params = load_params()
    promote_cfg = params["promote"]
    name = params["mlflow"]["registered_model_name"]
    alias = params["mlflow"]["production_alias"]

    metrics = json.loads(Path(params["evaluate"]["metrics_file"]).read_text())
    run_id = json.loads(Path(params["train"]["run_info_file"]).read_text())["run_id"]
    new_f1 = metrics["test_f1_macro"]

    setup_mlflow(params)
    client = MlflowClient()
    current_version, current_f1 = get_current_production(client, name, alias)

    promote, reason = should_promote(
        new_f1, current_f1, promote_cfg["min_test_f1"], promote_cfg["require_improvement"]
    )

    import mlflow
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    client.set_registered_model_alias(name, "challenger", mv.version)
    client.update_model_version(name, mv.version, description=reason)
    tags = {
        "test_f1_macro": f"{new_f1:.4f}",
        "test_accuracy": f"{metrics['test_accuracy']:.4f}",
        "status": "approved" if promote else "rejected",
        "decision_reason": reason,
    }
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, v)

    result = {
        "run_id": run_id,
        "registered_version": mv.version,
        "test_f1_macro": new_f1,
        "previous_production_version": current_version,
        "previous_production_f1": current_f1,
        "promoted": promote,
        "reason": reason,
        "production_version": current_version,
    }

    if promote:
        client.set_registered_model_alias(name, alias, mv.version)
        result["production_version"] = mv.version
        print(f"PROMOTED: {name} v{mv.version} is now @{alias}. {reason}")
    else:
        print(f"NOT PROMOTED: v{mv.version} registered as @challenger only. {reason}. "
              f"Production stays at version {current_version}.")

    out = Path(promote_cfg["output_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", metavar="VERSION",
                        help="move @production back to this registered version")
    args = parser.parse_args()
    rollback(args.rollback) if args.rollback else main()
