from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.tank_balance import (
    TANKS,
    build_feature_matrix,
    fit_tank_balance,
    load_dataset,
)


def test_loader_parses_hand_made_frame_and_feature_shape(tmp_path):
    source = tmp_path / "small_dataset.csv"
    pd.DataFrame(
        {
            " DATETIME ": ["01/01/16 00", "01/01/16 01"],
            " F_PU1 ": [1.25, 2.5],
            " S_PU1 ": [0, 1],
            " L_T1 ": [2.0, 2.25],
        }
    ).to_csv(source, index=False)

    df = load_dataset(source)
    features = build_feature_matrix(df, ["F_PU1"], ["S_PU1"])

    assert list(df.columns) == ["DATETIME", "F_PU1", "S_PU1", "L_T1"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tolist() == [
        pd.Timestamp("2016-01-01 00:00:00"),
        pd.Timestamp("2016-01-01 01:00:00"),
    ]
    assert features.shape == (2, 5)
    np.testing.assert_array_equal(features[:, :2], [[1.25, 0], [2.5, 1]])
    np.testing.assert_array_equal(features[:, 2:4].sum(axis=1), [1.0, 1.0])
    np.testing.assert_array_equal(features[:, 4], [1.0, 1.0])

    lagged_features = build_feature_matrix(
        df,
        ["F_PU1"],
        ["S_PU1"],
        lags=(1, 2),
    )
    assert lagged_features.shape == (2, 9)
    np.testing.assert_array_equal(lagged_features[1, 2:4], [1.25, 0])
    assert np.isnan(lagged_features[0, 2:6]).all()


def test_default_fit_matches_pre_lag_baseline_on_hand_made_frame():
    row_count = 48
    step = np.arange(row_count, dtype=float)
    frame = pd.DataFrame(
        {
            "F_PU1": step % 7,
            "S_PU1": (step % 3 == 0).astype(float),
        },
        index=pd.date_range("2016-01-01", periods=row_count, freq="h"),
    )
    for tank_number, tank in enumerate(TANKS, start=1):
        changes = ((step + tank_number) % 5 - 2) * 0.1
        frame[f"L_{tank}"] = 10 + np.cumsum(changes)

    rounded = frame.round(2)
    flows = [column for column in rounded.columns if column.startswith("F_")]
    statuses = [column for column in rounded.columns if column.startswith("S_")]
    hours = pd.get_dummies(rounded.index.hour).astype(float).values
    features = np.hstack(
        [
            rounded[flows].values,
            rounded[statuses].values,
            hours,
            np.ones((len(rounded), 1)),
        ]
    )
    split = int(0.8 * len(rounded))
    expected = {}
    for tank in TANKS:
        changes = rounded[f"L_{tank}"].diff().values
        train_x = features[1:split]
        train_y = changes[1:split]
        weights = np.linalg.solve(
            train_x.T @ train_x + np.eye(train_x.shape[1]),
            train_x.T @ train_y,
        )
        calibration_residual = changes[split:] - features[split:] @ weights
        expected[tank] = (
            weights,
            np.quantile(np.abs(calibration_residual), 0.998),
            1
            - np.var(calibration_residual)
            / np.var(changes[split:]),
        )

    actual = fit_tank_balance(frame)

    for tank in TANKS:
        np.testing.assert_allclose(actual[tank].weights, expected[tank][0])
        assert actual[tank].threshold == pytest.approx(expected[tank][1])
        assert actual[tank].calibration_r2 == pytest.approx(expected[tank][2])


def test_locked_test_dataset_path_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("XR_FINAL_EVAL", raising=False)
    locked_path = tmp_path / "BATADAL_test_dataset.csv"

    with pytest.raises(RuntimeError, match="Test set is locked until Phase F"):
        load_dataset(locked_path)
