"""K-means clustering of products by nutritional profile."""

from configparser import ConfigParser
from typing import Optional

from pyspark.ml.clustering import KMeans, KMeansModel
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import DataFrame

from src.config import load_config


class KMeansClusterer:
    """Fits and evaluates a k-means model on a 'features' column."""

    def __init__(self, config: Optional[ConfigParser] = None) -> None:
        self.config = config or load_config()
        clustering = self.config["clustering"]
        self.k = int(clustering["k"])
        self.seed = int(clustering["seed"])
        self.max_iter = int(clustering["max_iter"])
        self.model: Optional[KMeansModel] = None

    def fit(self, df: DataFrame) -> KMeansModel:
        kmeans = KMeans(
            k=self.k,
            seed=self.seed,
            maxIter=self.max_iter,
            featuresCol="features",
            predictionCol="cluster",
        )
        self.model = kmeans.fit(df)
        return self.model

    def transform(self, df: DataFrame) -> DataFrame:
        if self.model is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        return self.model.transform(df)

    def cluster_sizes(self) -> list:
        if self.model is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        return self.model.summary.clusterSizes

    def silhouette(self, predictions: DataFrame) -> float:
        evaluator = ClusteringEvaluator(
            featuresCol="features", predictionCol="cluster", metricName="silhouette"
        )
        return float(evaluator.evaluate(predictions))
