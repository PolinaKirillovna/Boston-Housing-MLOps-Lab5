"""Feature preparation for clustering.

All work stays inside Spark (RDD / DataFrame APIs) — we never collect the data
into pandas. The numeric parsing and outlier filtering are done on an RDD.
"""

from configparser import ConfigParser
from typing import List, Optional

from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql.types import DoubleType, StructField, StructType

from src.config import load_config

# Plausible per-100g upper bound (grams or kJ for energy); values outside are noise.
MAX_PLAUSIBLE_VALUE = 10000.0


def parse_value(raw) -> Optional[float]:
    """Parse a raw cell into a float, or return None if missing/implausible."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value < 0.0 or value > MAX_PLAUSIBLE_VALUE:
        return None
    return value


class FeaturePreprocessor:
    """Turns raw product rows into a scaled feature vector for clustering."""

    def __init__(self, config: Optional[ConfigParser] = None) -> None:
        self.config = config or load_config()
        self.feature_cols: List[str] = [
            col.strip() for col in self.config["clustering"]["features"].split(",")
        ]

    def clean(self, df: DataFrame) -> DataFrame:
        """Parse the feature columns to doubles and drop invalid rows via RDD."""
        cols = self.feature_cols
        n = len(cols)
        parse = parse_value  # module-level function: safe to ship to executors

        cleaned_rdd = (
            df.select(*cols)
            .rdd.map(lambda row: tuple(parse(row[i]) for i in range(n)))
            .filter(lambda values: all(v is not None for v in values))
        )

        schema = StructType([StructField(col, DoubleType(), False) for col in cols])
        return df.sparkSession.createDataFrame(cleaned_rdd, schema)

    def assemble(self, df: DataFrame) -> DataFrame:
        """Assemble and standardise features into a single 'features' vector."""
        assembler = VectorAssembler(inputCols=self.feature_cols, outputCol="raw_features")
        scaler = StandardScaler(
            inputCol="raw_features", outputCol="features", withMean=True, withStd=True
        )
        pipeline = Pipeline(stages=[assembler, scaler])
        return pipeline.fit(df).transform(df)
