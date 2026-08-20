"""Transform tests that run a real (tiny, local) Spark session.

These exercise the actual bronze->silver->gold logic on a handful of rows, so the
pipeline is verified without any cloud, Delta JARs, or large data.
"""
import pytest

pyspark = pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402

from data.pipeline import to_gold, to_silver  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = (SparkSession.builder.appName("test").master("local[1]")
         .config("spark.driver.memory", "1g").getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def _bronze(spark):
    rows = [
        ("2025-01-01T00:00:00", "north", "500.0", "50.0"),
        ("2025-01-01T01:00:00", "north", "520.0", "51.0"),
        ("2025-01-01T01:00:00", "north", "520.0", "51.0"),  # duplicate
        ("2025-01-02T00:00:00", "north", "530.0", "52.0"),
        ("2025-01-01T00:00:00", "south", "600.0", "60.0"),
        ("2025-01-01T02:00:00", "north", None, "53.0"),      # null load -> dropped
    ]
    return spark.createDataFrame(rows, ["timestamp", "region", "load_mw", "price_mwh"])


def test_silver_dedupes_and_drops_nulls(spark):
    silver = to_silver(_bronze(spark))
    # 6 input rows -> drop 1 dup + 1 null = 4
    assert silver.count() == 4
    assert "date" in silver.columns and "hour" in silver.columns


def test_gold_aggregates_by_region_date(spark):
    gold = to_gold(to_silver(_bronze(spark)))
    cols = set(gold.columns)
    assert {"region", "date", "avg_load_mw", "peak_load_mw", "is_anomaly"} <= cols
    # north has 2 distinct dates, south has 1 -> 3 gold rows
    assert gold.count() == 3
