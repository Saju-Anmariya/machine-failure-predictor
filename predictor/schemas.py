"""Request/response models for the API (validated by Pydantic)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RiskLevel = Literal["ok", "warning", "critical"]


class SensorReading(BaseModel):
    """One snapshot of a machine's sensors. Ranges are generous physical bounds."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "machine_type": "M",
                "air_temperature_k": 300.1,
                "process_temperature_k": 310.2,
                "rotational_speed_rpm": 1500,
                "torque_nm": 42.5,
                "tool_wear_min": 120,
            }
        }
    )

    machine_type: Literal["L", "M", "H"] = Field(description="Quality variant: L, M or H")
    air_temperature_k: float = Field(ge=250, le=350)
    process_temperature_k: float = Field(ge=250, le=400)
    rotational_speed_rpm: float = Field(ge=0, le=5000)
    torque_nm: float = Field(ge=0, le=200)
    tool_wear_min: float = Field(ge=0, le=500)

    def to_record(self) -> dict:
        """Convert to the column names the model was trained on."""
        return {
            "type": self.machine_type,
            "air_temperature_k": self.air_temperature_k,
            "process_temperature_k": self.process_temperature_k,
            "rotational_speed_rpm": self.rotational_speed_rpm,
            "torque_nm": self.torque_nm,
            "tool_wear_min": self.tool_wear_min,
        }


class MachineReading(SensorReading):
    machine_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    timestamp: datetime | None = Field(default=None, description="Defaults to server time")


class Finding(BaseModel):
    code: str
    severity: Literal["warning", "critical"]
    message: str


class Prediction(BaseModel):
    failure_probability: float
    risk_level: RiskLevel
    will_fail: bool
    derived: dict[str, float]
    findings: list[Finding]


class BatchRequest(BaseModel):
    readings: list[SensorReading] = Field(min_length=1, max_length=1000)


class Alert(BaseModel):
    id: int
    machine_id: str
    level: Literal["warning", "critical"]
    failure_probability: float
    message: str
    timestamp: datetime
    acknowledged: bool = False
