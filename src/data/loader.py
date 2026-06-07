"""Load the OpenFoodFacts CSV export into Spark and take a sample."""

from configparser import ConfigParser
from typing import Optional

from pyspark.sql import DataFrame, SparkSession

from src.config import load_config


class ProductDataLoader:
    """Loads the tab-separated OpenFoodFacts export and samples it."""

    def __init__(self, spark: SparkSession, config: Optional[ConfigParser] = None) -> None:
        self.spark = spark
        self.config = config or load_config()

    def load(self, path: Optional[str] = None) -> DataFrame:
        path = path or self.config["data"]["input_path"]
        # The OpenFoodFacts export is UTF-8, tab-separated, with a header row.
        return (
            self.spark.read.option("header", True)
            .option("sep", "\t")
            .option("quote", "")
            .option("mode", "DROPMALFORMED")
            .csv(path)
        )

    def sample(self, df: DataFrame, fraction: Optional[float] = None) -> DataFrame:
        if fraction is None:
            fraction = self.config.getfloat("clustering", "sample_fraction")
        if fraction >= 1.0:
            return df
        seed = self.config.getint("clustering", "seed")
        return df.sample(withReplacement=False, fraction=fraction, seed=seed)
