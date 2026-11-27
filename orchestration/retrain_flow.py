"""
Orchestration (Hayder's part): a Prefect flow that simulates the arrival of
new production audio, re-extracts features, retrains the model, and -
depending on how we agree to wire drift detection (Khaled's monitoring
stage) - optionally promotes the new model.

For now this calls `dvc repro` for each relevant stage so DVC stays the
single source of truth for how the pipeline is actually run; Prefect just
adds scheduling, retries, and observability on top.

Usage (ad-hoc run):
    python orchestration/retrain_flow.py

Usage (deploy on a schedule, e.g. nightly):
    prefect deployment build orchestration/retrain_flow.py:retrain_flow \
        --name nightly-retrain --cron "0 2 * * *"
"""
import subprocess

from prefect import flow, task


@task(retries=2, retry_delay_seconds=30)
def simulate_new_production_data() -> str:
    """Placeholder for pulling freshly-collected audio clips.

    In v1 we don't have a real production data source, so this step is a
    stand-in: it represents where we'd drop newly recorded clips into
    data/raw/ before re-running the pipeline. Swap this out once Khaled's
    monitoring stage tells us drift was detected and real new data exists.
    """
    print("Simulating ingestion of new production audio clips...")
    return "ok"


@task(retries=1)
def run_dvc_stage(stage_name: str) -> None:
    print(f"Running DVC stage: {stage_name}")
    result = subprocess.run(
        ["dvc", "repro", stage_name],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"DVC stage '{stage_name}' failed")


@task
def check_drift_placeholder() -> bool:
    """Stub for Khaled's EvidentlyAI drift check.

    Should return True if drift was detected on the extracted features
    (e.g. mean energy or spectral centroid shift beyond a threshold),
    which would justify a full retrain + promotion cycle.
    """
    print("Drift check placeholder — wire this to EvidentlyAI (monitoring stage).")
    return True


@flow(name="audio-kws-retrain-flow")
def retrain_flow():
    simulate_new_production_data()
    drift_detected = check_drift_placeholder()

    if not drift_detected:
        print("No drift detected — skipping retrain.")
        return

    run_dvc_stage("extract_features")
    run_dvc_stage("train")
    run_dvc_stage("evaluate")
    print("Retrain cycle complete. Promotion to MLflow Model Registry is Khaled's step.")


if __name__ == "__main__":
    retrain_flow()
