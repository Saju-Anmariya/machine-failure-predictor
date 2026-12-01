"""Shared fixtures: a small synthetic dataset and a quickly trained model.

Tests run offline and in a few seconds. They check that the pipeline works,
not how good the model is - model quality is measured on the real dataset
by `python -m predictor.train`.
"""

from __future__ import annotations

import pytest

from predictor.train import train
from tests.synthetic import make_dataset


@pytest.fixture(scope="session")
def dataset_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "ai4i2020.csv"
    make_dataset(n=3000, seed=0).to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained(dataset_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    model_path, reports = out / "model.joblib", out / "reports"
    report = train(dataset_path, model_path, reports, quick=True, make_figures=False)
    return {"model_path": model_path, "reports": reports, "report": report}


@pytest.fixture()
def client(trained, monkeypatch):
    from fastapi.testclient import TestClient

    from predictor import api

    monkeypatch.setenv("MODEL_PATH", str(trained["model_path"]))
    api.state["monitor"].reset()
    with TestClient(api.app) as c:
        yield c


NORMAL = {
    "machine_type": "M",
    "air_temperature_k": 300.0,
    "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1550,
    "torque_nm": 40.0,
    "tool_wear_min": 50,
}

# Small temperature gap at low speed: the heat-dissipation failure pattern.
RISKY = {**NORMAL, "process_temperature_k": 307.5, "rotational_speed_rpm": 1250, "torque_nm": 55.0}
