"""Shared code for the analysis notebooks (03, 04 and 05).

Every notebook imports these functions, so all of them start Spark, read the
clean table and define the helper columns in exactly the same way.
"""
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Where notebook 02 saved the clean table
CLEAN_PATH = "outputs/lichess/clean/v1"

# Colours used in every chart
GREEN = "#1F7A4D"
ORANGE = "#D9822B"
GREY = "#8A8A8A"
BLUE = "#2B5C8A"

SPEED_ORDER = ["UltraBullet", "Bullet", "Blitz", "Rapid", "Classical", "Correspondence"]
LEVEL_ORDER = ["Under 1200", "1200-1599", "1600-1999", "2000+"]


def start_spark(app_name="DDAM2627 - Lichess"):
    """Return the running Spark session, or start a local one (2 cores, 4 GB)."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = SparkSession.getActiveSession()
    if spark is None:
        spark = (
            SparkSession.builder
            .appName(app_name)
            .master("local[2]")
            .config("spark.driver.memory", "4g")
            .getOrCreate()
        )
    spark.sparkContext.setLogLevel("ERROR")
    # Lichess dates, times and account creation times are in UTC
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    return spark


def count_true(condition):
    """Count the rows where a condition is true."""
    return F.sum(F.when(condition, 1).otherwise(0))


def read_clean(spark, path=CLEAN_PATH):
    """Read the clean table written by notebook 02, without the long Moves column.

    We pass the Parquet files one by one, because listing a folder needs
    hadoop.dll on Windows.
    """
    files = sorted(str(p) for p in Path(path).glob("*.parquet"))
    assert files, f"No Parquet files in {path}: run notebook 02 first"
    return spark.read.parquet(*files).drop("Moves")


def elo_expected(rating_diff):
    """Expected score from a rating difference, with the Elo formula.

    rating_diff is the player's rating minus the opponent's rating.
    """
    return 1 / (1 + F.pow(F.lit(10.0), -rating_diff / 400))


def add_helper_columns(games):
    """Add the columns that the analysis notebooks share.

    - speed: the Lichess speed label, taken from Event (as in notebook 01)
    - opening_family: the part of Opening before the colon (as in notebook 01)
    - gap, abs_gap: White's rating minus Black's rating, and its absolute value
    - avg_elo, level: the average rating of the two players, and its band
    - white_score: 1 if White wins, 0.5 for a draw, 0 if White loses
    - white_expected: White's expected score from the ratings (Elo formula)
    """
    games = games.withColumn("speed", F.regexp_extract("Event", "(UltraBullet|Bullet|Blitz|Rapid|Classical|Correspondence)", 1))
    games = games.withColumn("opening_family", F.trim(F.split("Opening", ":")[0]))
    games = games.withColumn("gap", F.col("WhiteElo") - F.col("BlackElo"))
    games = games.withColumn("abs_gap", F.abs("gap"))
    games = games.withColumn("avg_elo", (F.col("WhiteElo") + F.col("BlackElo")) / 2)
    games = games.withColumn(
        "level",
        F.when(F.col("avg_elo") < 1200, "Under 1200")
        .when(F.col("avg_elo") < 1600, "1200-1599")
        .when(F.col("avg_elo") < 2000, "1600-1999")
        .otherwise("2000+"),
    )
    games = games.withColumn(
        "white_score",
        F.when(F.col("Result") == "1-0", 1.0).when(F.col("Result") == "0-1", 0.0).when(F.col("Result") == "1/2-1/2", 0.5),
    )
    games = games.withColumn("white_expected", elo_expected(F.col("gap")))
    return games
