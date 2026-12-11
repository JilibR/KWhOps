import mlflow
import pytest


@pytest.fixture(autouse=True)
def isolate_mlflow(tmp_path, monkeypatch):
    tracking_uri = tmp_path.joinpath("mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.tracing.disable()
    yield
    mlflow.tracing.enable()