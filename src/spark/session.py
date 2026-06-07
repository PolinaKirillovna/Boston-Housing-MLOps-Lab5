"""Spark session factory.

All Spark configuration lives here, in a dedicated module, so that resource
settings (memory, parallelism) are defined in one place and kept out of the
business logic.
"""

from configparser import ConfigParser
from typing import Optional

from pyspark.sql import SparkSession

from src.config import load_config


def build_spark_session(config: Optional[ConfigParser] = None) -> SparkSession:
    config = config or load_config()
    spark_cfg = config["spark"]

    spark = (
        SparkSession.builder.appName(spark_cfg["app_name"])
        .master(spark_cfg["master"])
        .config("spark.driver.memory", spark_cfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", spark_cfg["shuffle_partitions"])
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(spark_cfg.get("log_level", "WARN"))
    return spark
