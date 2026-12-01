"""Tests for optional MLflow tracking."""
import pytest

from eurostay.tracking import _flatten, log_run


def test_flatten():
    assert _flatten({"test": {"mae": 1.0}, "n": 3}) == {"test.mae": 1.0, "n": 3}


def test_tracking_is_off_without_uri(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert log_run("exp", "run", {"a": 1}, {"m": 1.0}) is None


def test_logs_a_run_to_a_local_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")  # skipped where mlflow isn't installed
    uri = f"sqlite:///{tmp_path.joinpath('mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", tmp_path.joinpath("artifacts").as_uri())
    artifact = tmp_path / "report.md"
    artifact.write_text("# report")

    run_id = log_run("unit-test", "run-1", params={"lr": 0.03, "grid": {"leaves": 63}},
                     metrics={"test": {"mae_eur": 71.0, "is_good": True}}, artifacts=[artifact],
                     tags={"split": "grouped"})

    run = mlflow.MlflowClient(uri).get_run(run_id)
    assert run.data.params == {"lr": "0.03", "grid.leaves": "63"}
    assert run.data.metrics == {"test.mae_eur": 71.0}          # booleans aren't logged as metrics
    assert run.data.tags["split"] == "grouped"
    assert [a.path for a in mlflow.MlflowClient(uri).list_artifacts(run_id)] == ["report.md"]
