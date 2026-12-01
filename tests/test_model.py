import json

import pytest

from predictor.model import FailurePredictor
from predictor.schemas import SensorReading
from tests.conftest import NORMAL, RISKY


def test_training_writes_artifacts(trained):
    assert trained["model_path"].exists()
    report = json.loads((trained["reports"] / "metrics.json").read_text())
    assert len(report["model_comparison"]) == 6  # 3 models x 2 feature sets
    assert (trained["reports"] / "metrics.md").exists()


def test_threshold_and_metrics_are_sane(trained):
    p = FailurePredictor.load(trained["model_path"])
    assert 0 < p.warning_threshold < p.threshold < 1
    m = p.info()["test_metrics"]
    assert 0 <= m["pr_auc"] <= 1 and 0 <= m["roc_auc"] <= 1
    # Even on small synthetic data the model must beat random guessing
    assert m["pr_auc"] > m["base_rate"]


def test_risky_reading_scores_higher_than_normal(trained):
    p = FailurePredictor.load(trained["model_path"])
    normal, risky = p.predict([SensorReading(**NORMAL).to_record(), SensorReading(**RISKY).to_record()])
    assert 0 <= normal["failure_probability"] <= 1
    assert risky["failure_probability"] > normal["failure_probability"]
    assert risky["risk_level"] in {"warning", "critical"}


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="predictor.train"):
        FailurePredictor.load(tmp_path / "missing.joblib")
