"""Core analytics the agents call.

These are plain functions with no LLM and no Spark dependency at query time — the
agents query the *serving* layer (the gold Parquet/Delta files) via pandas. Keeping
this logic separate makes it directly unit-testable and keeps the agent layer thin.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

LAKE_ROOT = os.getenv("GRIDOPS_LAKE_ROOT", "lake")
GOLD_PATH = f"{LAKE_ROOT}/gold/grid_daily"


def load_gold(gold_path: str = GOLD_PATH) -> pd.DataFrame:
    """Read the gold daily table (Spark writes a directory of parquet part-files)."""
    df = pd.read_parquet(gold_path)
    return df.sort_values(["region", "date"]).reset_index(drop=True)


def region_summary(df: pd.DataFrame, region: str) -> dict:
    """Latest snapshot + recent averages for one region."""
    r = df[df["region"] == region]
    if r.empty:
        raise ValueError(f"No data for region '{region}'")
    latest = r.iloc[-1]
    return {
        "region": region,
        "days_of_data": int(len(r)),
        "latest_date": str(latest["date"]),
        "latest_peak_load_mw": round(float(latest["peak_load_mw"]), 1),
        "avg_load_mw_7d": round(float(r["avg_load_mw"].tail(7).mean()), 1),
        "avg_price_mwh_7d": round(float(r["avg_price_mwh"].tail(7).mean()), 2),
        "anomaly_days": int(r["is_anomaly"].sum()),
    }


def seasonal_naive_forecast(series: list[float], horizon: int = 7,
                            season: int = 7) -> list[float]:
    """Baseline forecast: repeat the last full season, nudged by recent trend.

    A deliberately simple, defensible baseline (the kind you benchmark a SARIMA
    or Prophet model against). Deterministic and unit-tested.
    """
    if len(series) < season:
        # Not enough history: fall back to a flat mean forecast.
        mean = float(np.mean(series)) if series else 0.0
        return [round(mean, 2)] * horizon

    arr = np.asarray(series, dtype=float)
    last_season = arr[-season:]
    # Simple linear trend over the observed window.
    x = np.arange(len(arr))
    slope = float(np.polyfit(x, arr, 1)[0])

    preds = []
    for i in range(horizon):
        base = last_season[i % season]
        preds.append(round(float(base + slope * (i + 1)), 2))
    return preds


def detect_anomalies(series: list[float], z_thresh: float = 2.5) -> list[int]:
    """Return indices whose z-score magnitude exceeds the threshold."""
    arr = np.asarray(series, dtype=float)
    if len(arr) < 2 or arr.std() == 0:
        return []
    z = (arr - arr.mean()) / arr.std()
    return [int(i) for i in np.where(np.abs(z) > z_thresh)[0]]
