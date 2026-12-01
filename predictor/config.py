"""Central configuration: paths, column names and domain limits.

Paths can be overridden with environment variables so the same code runs
locally, in tests and inside Docker.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = Path(os.getenv("DATA_PATH", PROJECT_ROOT / "data" / "ai4i2020.csv"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "model.joblib"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", PROJECT_ROOT / "reports"))
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

RANDOM_STATE = 42

# --- Column names -----------------------------------------------------------
# The raw CSV uses headers like "Air temperature [K]". We rename them to
# snake_case once, in predictor.data.load_raw, and use these names everywhere.
TYPE = "type"
AIR_TEMP = "air_temperature_k"
PROCESS_TEMP = "process_temperature_k"
ROT_SPEED = "rotational_speed_rpm"
TORQUE = "torque_nm"
TOOL_WEAR = "tool_wear_min"
TARGET = "machine_failure"

SENSOR_COLUMNS = [AIR_TEMP, PROCESS_TEMP, ROT_SPEED, TORQUE, TOOL_WEAR]

# Engineered, physically motivated features (see predictor.data.add_features)
TEMP_DIFF = "temp_diff_k"
POWER = "power_w"
STRAIN = "strain_min_nm"
ENGINEERED_COLUMNS = [TEMP_DIFF, POWER, STRAIN]

# Failure-mode flags. They describe *why* a failure happened, so they are
# only known after the fact. Using them as inputs would leak the answer into
# the model; we keep them only to analyse which failure types the model catches.
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAILURE_MODE_NAMES = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
    "RNF": "Random failure",
}

# Identifier columns: unique per row, carry no physical signal.
ID_COLUMNS = ["udi", "product_id"]

MACHINE_TYPES = ["L", "M", "H"]  # low / medium / high quality variant

# --- Domain limits ----------------------------------------------------------
# Operating limits published with the AI4I 2020 dataset description. The API
# reports them next to the ML probability so an operator can see *which*
# condition is drifting, not just a score.
HEAT_DISSIPATION_MAX_TEMP_DIFF_K = 8.6
HEAT_DISSIPATION_MAX_RPM = 1380
POWER_MIN_W = 3500
POWER_MAX_W = 9000
STRAIN_LIMIT_BY_TYPE = {"L": 11_000, "M": 12_000, "H": 13_000}
TOOL_WEAR_REPLACE_MIN = 200

# Risk bands. The alert threshold itself is learned during training
# (stored in the model artifact); the warning band starts at this fraction
# of it so operators get an early heads-up before a critical alert.
WARNING_FRACTION_OF_THRESHOLD = 0.5
