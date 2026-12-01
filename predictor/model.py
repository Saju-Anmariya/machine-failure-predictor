"""Load the trained artifact and score sensor readings."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from predictor import config as C
from predictor.data import add_features
from predictor.rules import check_limits, derived_values


class FailurePredictor:
    def __init__(self, artifact: dict):
        self.artifact = artifact
        self.pipeline = artifact["pipeline"]
        self.threshold: float = artifact["threshold"]
        self.warning_threshold: float = artifact["warning_threshold"]
        self.columns = artifact["numeric_columns"] + artifact["categorical_columns"]

    @classmethod
    def load(cls, path: str | Path = C.MODEL_PATH) -> FailurePredictor:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run `python -m predictor.train` first.")
        return cls(joblib.load(path))

    def risk_level(self, probability: float) -> str:
        if probability >= self.threshold:
            return "critical"
        if probability >= self.warning_threshold:
            return "warning"
        return "ok"

    def predict(self, readings: list[dict]) -> list[dict]:
        """Score a batch of readings (dicts keyed by the config column names)."""
        frame = add_features(pd.DataFrame(readings))[self.columns]
        probabilities = self.pipeline.predict_proba(frame)[:, 1]
        results = []
        for reading, p in zip(readings, probabilities, strict=True):
            p = float(p)
            results.append(
                {
                    "failure_probability": round(p, 4),
                    "risk_level": self.risk_level(p),
                    "will_fail": p >= self.threshold,
                    "derived": {k: round(v, 2) for k, v in derived_values(reading).items()},
                    "findings": check_limits(reading),
                }
            )
        return results

    def info(self) -> dict:
        a = self.artifact
        return {
            "model_name": a["model_name"],
            "use_engineered_features": a["use_engineered"],
            "features": self.columns,
            "alert_threshold": round(self.threshold, 4),
            "warning_threshold": round(self.warning_threshold, 4),
            "trained_at": a["trained_at"],
            "sklearn_version": a["sklearn_version"],
            "n_train": a["n_train"],
            "test_metrics": a["metrics"],
        }
