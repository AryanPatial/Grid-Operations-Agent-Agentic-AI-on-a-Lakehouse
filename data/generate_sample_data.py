"""Generate synthetic hourly grid data (load + price) for the pipeline.

Produces realistic-looking energy operations data with daily and weekly
seasonality, a mild upward trend, noise, and a few injected anomalies (spikes)
so the anomaly-detection step downstream has something to find.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
from datetime import datetime, timedelta


def generate(rows_days: int = 120, seed: int = 42) -> list[dict]:
    random.seed(seed)
    start = datetime(2025, 1, 1)
    out: list[dict] = []
    for h in range(rows_days * 24):
        ts = start + timedelta(hours=h)
        hour = ts.hour
        dow = ts.weekday()

        # Daily double-peak load shape (morning + evening), weekday uplift.
        daily = 600 + 250 * math.sin((hour - 6) / 24 * 2 * math.pi) \
            + 180 * math.sin((hour - 18) / 12 * 2 * math.pi)
        weekly = 120 if dow < 5 else -80
        trend = 0.05 * h
        load = max(50.0, daily + weekly + trend + random.gauss(0, 40))

        # Price loosely tracks load with its own noise.
        price = max(5.0, 20 + 0.06 * load + random.gauss(0, 6))

        # Inject occasional anomalies (~0.5% of rows).
        if random.random() < 0.005:
            load *= random.choice([1.8, 0.3])
            price *= 1.6

        out.append({
            "timestamp": ts.isoformat(),
            "region": random.choice(["north", "south", "coast", "west"]),
            "load_mw": round(load, 2),
            "price_mwh": round(price, 2),
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=120)
    p.add_argument("--out", type=str, default="data/raw/grid.csv")
    args = p.parse_args()

    rows = generate(args.days)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
