import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.forecast import DATA, FEATURES, build_pipeline, load_data, make_features, metrics, predict_new
from sklearn.tree import DecisionTreeRegressor


def test_data_order_and_integrity():
    df = load_data(DATA)
    assert len(df) == 17379
    assert not df.duplicated(["dteday", "hr"]).any()
    assert df["cnt"].isna().sum() == 0
    assert df["dteday"].is_monotonic_increasing


def test_target_leakage_columns_excluded():
    df = load_data(DATA)
    x = make_features(df)
    assert x.columns.tolist() == FEATURES
    assert not {"cnt", "casual", "registered", "instant"}.intersection(x.columns)


def test_pipeline_fit_predict_and_metrics():
    df = load_data(DATA).iloc[:100]
    x, y = make_features(df), df.cnt
    model = build_pipeline(DecisionTreeRegressor(max_depth=3, random_state=42))
    model.fit(x.iloc[:80], y.iloc[:80])
    pred = model.predict(x.iloc[80:])
    assert pred.shape == (20,)
    assert all(np.isfinite(v) for v in metrics(y.iloc[80:], pred).values())


def test_prediction_rejects_target_leakage():
    row = load_data(DATA).iloc[:1].copy()
    with pytest.raises(ValueError, match="cible"):
        predict_new(row)


def test_bad_path_is_reported():
    with pytest.raises(FileNotFoundError):
        load_data(ROOT / "absent.csv")
