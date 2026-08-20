"""Run the full pipeline end to end: generate data -> medallion pipeline.

    python -m scripts.run_pipeline --days 120
"""
from __future__ import annotations

import argparse
import os

from data.generate_sample_data import generate
import csv

from data.pipeline import run


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=120)
    p.add_argument("--raw", type=str, default="data/raw/grid.csv")
    args = p.parse_args()

    rows = generate(args.days)
    os.makedirs(os.path.dirname(args.raw), exist_ok=True)
    with open(args.raw, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Generated {len(rows)} raw rows -> {args.raw}")

    gold_path = run(args.raw)
    print(f"Done. Gold table: {gold_path}")


if __name__ == "__main__":
    main()
