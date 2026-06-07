"""Clustering pipeline entrypoint.

Loads the OpenFoodFacts export, samples a fraction of it (10% by default),
builds nutritional features and runs k-means, writing cluster assignments.
"""

import logging

from src.clustering.kmeans import KMeansClusterer
from src.config import load_config
from src.data.loader import ProductDataLoader
from src.features.preprocess import FeaturePreprocessor
from src.spark.session import build_spark_session

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("clustering")


def run() -> None:
    config = load_config()
    spark = build_spark_session(config)
    try:
        loader = ProductDataLoader(spark, config)
        sampled = loader.sample(loader.load())
        logger.info("Sampled product rows: %d", sampled.count())

        preprocessor = FeaturePreprocessor(config)
        cleaned = preprocessor.clean(sampled)
        logger.info("Rows after cleaning: %d", cleaned.count())
        features = preprocessor.assemble(cleaned)

        clusterer = KMeansClusterer(config)
        clusterer.fit(features)
        predictions = clusterer.transform(features)

        logger.info("Cluster sizes: %s", clusterer.cluster_sizes())
        logger.info("Silhouette score: %.4f", clusterer.silhouette(predictions))

        output_path = config["data"]["output_path"]
        (
            predictions.select(*preprocessor.feature_cols, "cluster")
            .write.mode("overwrite")
            .option("header", True)
            .csv(output_path)
        )
        logger.info("Cluster assignments written to %s", output_path)
    finally:
        spark.stop()


if __name__ == "__main__":
    run()
