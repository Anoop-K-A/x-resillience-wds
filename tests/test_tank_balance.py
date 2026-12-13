from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.tank_balance import build_feature_matrix, load_dataset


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


def test_locked_test_dataset_path_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("XR_FINAL_EVAL", raising=False)
    locked_path = tmp_path / "BATADAL_test_dataset.csv"

    with pytest.raises(RuntimeError, match="Test set is locked until Phase F"):
        load_dataset(locked_path)
