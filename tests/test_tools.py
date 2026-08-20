import numpy as np

from agents.tools import (
    detect_anomalies,
    region_summary,
    seasonal_naive_forecast,
)
import pandas as pd


def test_seasonal_naive_forecast_length_and_type():
    series = list(np.linspace(100, 200, 30))
    fc = seasonal_naive_forecast(series, horizon=7, season=7)
    assert len(fc) == 7
    assert all(isinstance(x, float) for x in fc)


def test_seasonal_naive_short_series_falls_back_to_mean():
    fc = seasonal_naive_forecast([10.0, 20.0, 30.0], horizon=4, season=7)
    assert fc == [20.0, 20.0, 20.0, 20.0]


def test_seasonal_naive_empty_series():
    assert seasonal_naive_forecast([], horizon=3) == [0.0, 0.0, 0.0]


def test_detect_anomalies_finds_spike():
    series = [100.0] * 20 + [500.0]  # obvious outlier at index 20
    idx = detect_anomalies(series, z_thresh=2.5)
    assert 20 in idx


def test_detect_anomalies_flat_series_none():
    assert detect_anomalies([5.0, 5.0, 5.0]) == []


def test_region_summary_shape():
    df = pd.DataFrame({
        "region": ["north"] * 8,
        "date": pd.date_range("2025-01-01", periods=8).astype(str),
        "avg_load_mw": np.linspace(500, 600, 8),
        "peak_load_mw": np.linspace(700, 800, 8),
        "avg_price_mwh": np.linspace(30, 40, 8),
        "is_anomaly": [False] * 7 + [True],
    })
    s = region_summary(df, "north")
    assert s["region"] == "north"
    assert s["days_of_data"] == 8
    assert s["anomaly_days"] == 1
