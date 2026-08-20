"""Medallion (bronze -> silver -> gold) lakehouse pipeline in PySpark.

Storage format is configurable:
  * ``parquet`` (default) — runs anywhere, no extra JARs. Used locally and in CI.
  * ``delta``  — Delta Lake tables. Native on Databricks; locally it pulls the
    Delta JARs from Maven on first run.

The transform functions (``to_silver``, ``to_gold``) are pure DataFrame->DataFrame
and are unit-tested directly on a tiny in-memory DataFrame — no I/O, no cloud.
"""
from __future__ import annotations

import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

STORAGE_FORMAT = os.getenv("GRIDOPS_STORAGE_FORMAT", "parquet")  # parquet | delta
LAKE_ROOT = os.getenv("GRIDOPS_LAKE_ROOT", "lake")


def build_spark(app_name: str = "grid-ops-pipeline") -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.driver.memory", "2g")
        .master(os.getenv("GRIDOPS_SPARK_MASTER", "local[2]"))
    )
    if STORAGE_FORMAT == "delta":
        # Delta session extensions; JARs resolved via configure_spark_with_delta_pip.
        from delta import configure_spark_with_delta_pip

        builder = (
            builder
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
        )
        spark = configure_spark_with_delta_pip(builder).getOrCreate()
    else:
        spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _write(df: DataFrame, path: str) -> None:
    df.write.format(STORAGE_FORMAT).mode("overwrite").save(path)


def _read(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.format(STORAGE_FORMAT).load(path)


# --- Transforms (pure, unit-tested) -----------------------------------------

def to_silver(bronze: DataFrame) -> DataFrame:
    """Clean + conform: type the timestamp, drop nulls/dupes, add calendar cols."""
    return (
        bronze
        .withColumn("timestamp", F.to_timestamp("timestamp"))
        .dropna(subset=["timestamp", "load_mw", "price_mwh"])
        .dropDuplicates(["timestamp", "region"])
        .withColumn("load_mw", F.col("load_mw").cast("double"))
        .withColumn("price_mwh", F.col("price_mwh").cast("double"))
        .withColumn("date", F.to_date("timestamp"))
        .withColumn("hour", F.hour("timestamp"))
        .filter(F.col("load_mw") > 0)
    )


def to_gold(silver: DataFrame) -> DataFrame:
    """Daily per-region metrics + a z-score anomaly flag on daily peak load."""
    daily = (
        silver.groupBy("region", "date")
        .agg(
            F.avg("load_mw").alias("avg_load_mw"),
            F.max("load_mw").alias("peak_load_mw"),
            F.avg("price_mwh").alias("avg_price_mwh"),
        )
    )
    w = Window.partitionBy("region")
    mean = F.avg("peak_load_mw").over(w)
    std = F.stddev("peak_load_mw").over(w)
    return (
        daily
        .withColumn("peak_z", (F.col("peak_load_mw") - mean) / std)
        .withColumn("is_anomaly", F.abs(F.col("peak_z")) > F.lit(2.5))
        .orderBy("region", "date")
    )


# --- Orchestration -----------------------------------------------------------

def run(raw_csv: str = "data/raw/grid.csv") -> str:
    spark = build_spark()
    bronze_path = f"{LAKE_ROOT}/bronze/grid"
    silver_path = f"{LAKE_ROOT}/silver/grid"
    gold_path = f"{LAKE_ROOT}/gold/grid_daily"

    bronze = spark.read.option("header", True).csv(raw_csv)
    _write(bronze, bronze_path)

    silver = to_silver(_read(spark, bronze_path))
    _write(silver, silver_path)

    gold = to_gold(silver)
    _write(gold, gold_path)

    anomalies = gold.filter(F.col("is_anomaly")).count()
    print(f"Pipeline complete. Gold rows={gold.count()}, anomalies flagged={anomalies}")
    print(f"Gold table at: {gold_path} (format={STORAGE_FORMAT})")
    spark.stop()
    return gold_path


if __name__ == "__main__":
    run()
