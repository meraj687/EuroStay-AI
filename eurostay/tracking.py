"""Optional experiment tracking with MLflow.

MLflow records every training run: settings (params), results (metrics) and
files (artifacts: reports, charts, model metadata), so you can compare runs
side by side in a web UI instead of digging through folders.

It is OFF unless MLFLOW_TRACKING_URI is set, so the project still works
without MLflow installed:

    $env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"   # PowerShell; runs go into a local SQLite file
    python -m eurostay.ml.train
    mlflow ui --backend-store-uri sqlite:///mlflow.db  # browse runs at http://localhost:5000 (pip install mlflow)

(MLflow 3 no longer accepts a plain "./mlruns" folder as the run store by
default; a database such as SQLite is the recommended local option.)
Artifacts go to MLFLOW_ARTIFACT_ROOT if set, otherwise MLflow's default ./mlruns folder.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger("eurostay.tracking")


def _flatten(d: dict, prefix: str = "") -> dict:
    """{"a": {"b": 1}} -> {"a.b": 1}. MLflow params and metrics are flat."""
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def log_run(experiment: str, run_name: str, params: dict, metrics: dict,
            artifacts: list[Path] = (), tags: dict | None = None) -> str | None:
    """Log one run to MLflow. Returns the run id, or None when tracking is off."""
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        return None
    try:
        import mlflow
    except ImportError:
        log.warning("MLFLOW_TRACKING_URI is set but mlflow isn't installed; skipping tracking.")
        return None

    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=os.getenv("MLFLOW_ARTIFACT_ROOT"))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v)[:500] for k, v in _flatten(params).items()})
        mlflow.log_metrics({k: float(v) for k, v in _flatten(metrics).items()
                            if isinstance(v, int | float) and not isinstance(v, bool)})
        mlflow.set_tags(tags or {})
        for path in artifacts:
            if Path(path).exists():
                mlflow.log_artifact(str(path))
    log.info("Logged MLflow run %s to %s (experiment '%s')", run.info.run_id, uri, experiment)
    return run.info.run_id
