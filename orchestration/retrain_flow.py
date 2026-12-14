"""
Continuous-training flow (Prefect): monitor -> retrain -> evaluate -> promote -> reload.

  1. fetch_production_data  pull new production data (placeholder; flaky on purpose
                            with --simulate-failure to demo retries)
  2. check_drift            EvidentlyAI compares production inputs to training data
     check_model_quality    live accuracy from /feedback vs test accuracy (concept drift)
                            Neither -> stop here.
  3. run_dvc_stage x3       `dvc repro` train / evaluate / promote. DVC stays the
                            single definition of HOW the pipeline runs; Prefect adds
                            WHEN (schedule/trigger), retries, timeouts, observability.
  4. promotion gate         promote.py only moves @production if the new model passes
                            the quality gate AND beats the current one.
  5. reload_api             if a model was promoted, tell the running API to load it.

Error handling / recovery, all visible in the Prefect UI:
  - retries + exponential backoff (+ jitter) on tasks that touch the outside
    world (data source, DVC, API): transient failures heal themselves.
  - timeout_seconds: a hung stage fails instead of blocking the flow forever.
  - non-critical failure tolerated: reload_api is called with return_state=True;
    if the API is down the flow logs a warning and still completes, because the
    model is already safely promoted in the registry (the API picks it up at
    its next restart).
  - critical failure fails the flow: if a DVC stage still fails after its
    retries, the flow stops (no half-promoted model) and on_failure hooks
    record an alert in reports/alerts.log.

Usage:
    prefect server start                                    # UI on http://127.0.0.1:4200
    set PREFECT_API_URL=http://127.0.0.1:4200/api            # (PowerShell: $env:PREFECT_API_URL=...)
    python orchestration/retrain_flow.py --source simulate --noise 0.5
    python orchestration/retrain_flow.py --source simulate --noise 0.5 --simulate-failure
    python orchestration/retrain_flow.py --serve             # scheduled deployment (nightly 02:00)
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.runtime import task_run
from prefect.tasks import exponential_backoff

# allow `python orchestration/retrain_flow.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_params  # noqa: E402
from src.monitoring.drift import run_drift_check, run_quality_check  # noqa: E402

ALERTS_LOG = Path("reports/alerts.log")


def record_alert(message: str) -> None:
    ALERTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ALERTS_LOG, "a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


# --- state-change hooks: called by Prefect when a flow run ends ---------------

def on_flow_failure(flow, flow_run, state):
    record_alert(f"FLOW FAILED: {flow_run.name} -> {state.message}")
    print(f"ALERT recorded in {ALERTS_LOG}: flow run {flow_run.name} failed")


def on_flow_completion(flow, flow_run, state):
    record_alert(f"flow completed: {flow_run.name}")


# --- tasks --------------------------------------------------------------------

@task(retries=3, retry_delay_seconds=exponential_backoff(backoff_factor=2),
      retry_jitter_factor=0.5, timeout_seconds=120)
def fetch_production_data(simulate_failure: bool = False) -> str:
    """Placeholder for pulling newly collected, labelled audio into data/raw/.

    With simulate_failure=True the first 2 attempts raise (like a storage
    bucket that is temporarily unreachable); Prefect retries with exponential
    backoff (2 s, 4 s, ...) and the 3rd attempt succeeds. In the UI the task
    shows Retrying -> Retrying -> Completed.
    """
    logger = get_run_logger()
    attempt = task_run.run_count
    if simulate_failure and attempt <= 2:
        logger.warning(f"attempt {attempt}: production storage unreachable (simulated)")
        raise ConnectionError("simulated: production storage unreachable")
    logger.info(f"attempt {attempt}: no labelled production data source in v1; "
                f"retraining on the current dataset")
    return "ok"


@task(retries=1, retry_delay_seconds=10, timeout_seconds=600)
def check_drift(source: str, noise) -> bool:
    logger = get_run_logger()
    summary = run_drift_check(load_params(), source=source, noise=noise)
    logger.info(json.dumps(summary, indent=2))
    return summary["dataset_drift"]


@task(retries=1, retry_delay_seconds=10)
def check_model_quality() -> bool:
    """Concept drift: live accuracy (from API /feedback) vs offline test accuracy."""
    logger = get_run_logger()
    summary = run_quality_check(load_params())
    logger.info(json.dumps(summary, indent=2))
    return summary["degraded"]


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=5),
      timeout_seconds=3600)
def run_dvc_stage(stage_name: str, force: bool = False) -> None:
    logger = get_run_logger()
    cmd = ["dvc", "repro", "--single-item", stage_name] + (["--force"] if force else [])
    logger.info("Running: " + " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(result.stdout[-3000:])
    if result.returncode != 0:
        logger.error(result.stderr[-3000:])
        raise RuntimeError(f"DVC stage '{stage_name}' failed (exit {result.returncode})")


@task
def read_promotion() -> dict:
    params = load_params()
    return json.loads(Path(params["promote"]["output_file"]).read_text())


@task(retries=2, retry_delay_seconds=3, timeout_seconds=90)
def reload_api(api_url: str) -> dict:
    import httpx
    r = httpx.post(f"{api_url}/reload-model", timeout=60)
    r.raise_for_status()
    return r.json()


# --- flow ---------------------------------------------------------------------

@flow(name="audio-kws-retrain-flow", log_prints=True,
      on_failure=[on_flow_failure], on_completion=[on_flow_completion])
def retrain_flow(source: str = "api", noise: float = None, force_retrain: bool = False,
                 simulate_failure: bool = False):
    logger = get_run_logger()

    drift = check_drift(source, noise)          # data drift (inputs, no labels needed)
    degraded = check_model_quality()            # concept drift (needs feedback labels)
    if not drift and not degraded and not force_retrain:
        logger.info("No data drift and no accuracy drop — skipping retrain.")
        return {"drift": False, "degraded": False, "retrained": False}
    logger.info(f"Retrain triggered: data_drift={drift}, accuracy_degraded={degraded}, "
                f"forced={force_retrain}")

    fetch_production_data(simulate_failure)
    # --force: there may be no new data, so DVC would otherwise see nothing changed.
    # Any of these failing (after retries) fails the whole flow: critical path.
    run_dvc_stage("train", force=True)
    run_dvc_stage("evaluate", force=True)
    run_dvc_stage("promote", force=True)

    promotion = read_promotion()
    logger.info(f"Promotion decision: {promotion['reason']}")

    if promotion["promoted"]:
        # Non-critical: tolerate failure instead of failing the flow.
        state = reload_api(os.environ.get("KWS_API_URL", "http://127.0.0.1:8000"),
                           return_state=True)
        if state.is_failed():
            logger.warning("API unreachable after retries; new model is in the registry "
                           "and will be served at the next API restart.")
            record_alert("API reload failed after promotion (non-critical)")
    return {"drift": drift, "degraded": degraded, "retrained": True, "promotion": promotion}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["api", "simulate"], default="api")
    parser.add_argument("--noise", type=float, default=None)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--simulate-failure", action="store_true",
                        help="make the data-fetch task fail twice to demo retries")
    parser.add_argument("--serve", action="store_true",
                        help="register a scheduled deployment (nightly 02:00) and serve it")
    a = parser.parse_args()
    if a.serve:
        retrain_flow.serve(name="nightly-retrain", cron="0 2 * * *",
                           parameters={"source": "api"})
    else:
        retrain_flow(source=a.source, noise=a.noise, force_retrain=a.force_retrain,
                     simulate_failure=a.simulate_failure)
