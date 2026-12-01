import math

import pandas as pd
import pytest

from predictor import config as C
from predictor.data import add_features, load_raw, normalise_columns, split_features_target
from predictor.rules import check_limits


def test_load_raw_normalises_headers(dataset_path):
    df = load_raw(dataset_path)
    for col in [C.TYPE, *C.SENSOR_COLUMNS, C.TARGET, *C.FAILURE_MODES]:
        assert col in df.columns
    assert set(df[C.TYPE]) <= set(C.MACHINE_TYPES)


def test_normalise_handles_kaggle_uid_header():
    df = normalise_columns(pd.DataFrame(columns=["UID", "Air temperature [K]"]))
    assert list(df.columns) == ["udi", C.AIR_TEMP]


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_raw(tmp_path / "nope.csv")


def test_engineered_features_are_physically_correct():
    row = pd.DataFrame(
        [{C.AIR_TEMP: 300.0, C.PROCESS_TEMP: 310.5, C.ROT_SPEED: 1500, C.TORQUE: 40.0, C.TOOL_WEAR: 100}]
    )
    out = add_features(row).iloc[0]
    assert out[C.TEMP_DIFF] == pytest.approx(10.5)
    assert out[C.POWER] == pytest.approx(40 * 1500 * 2 * math.pi / 60)
    assert out[C.STRAIN] == pytest.approx(4000)


def test_no_leakage_columns_in_features(dataset_path):
    X, y = split_features_target(load_raw(dataset_path))
    leaky = set(C.FAILURE_MODES) | set(C.ID_COLUMNS) | {C.TARGET}
    assert not leaky & set(X.columns)
    assert len(X) == len(y)


def test_rules_flag_each_failure_pattern():
    base = {
        C.TYPE: "L",
        C.AIR_TEMP: 300,
        C.PROCESS_TEMP: 310,
        C.ROT_SPEED: 1500,
        C.TORQUE: 40,
        C.TOOL_WEAR: 10,
    }
    assert check_limits(base) == []

    codes = lambda r: {f["code"] for f in check_limits(r) if f["severity"] == "critical"}  # noqa: E731
    assert "HDF" in codes({**base, C.PROCESS_TEMP: 308, C.ROT_SPEED: 1300})
    assert "PWF" in codes({**base, C.ROT_SPEED: 2800, C.TORQUE: 10})
    assert "OSF" in codes({**base, C.TOOL_WEAR: 200, C.TORQUE: 60})
    assert "TWF" in codes({**base, C.TOOL_WEAR: 215})
