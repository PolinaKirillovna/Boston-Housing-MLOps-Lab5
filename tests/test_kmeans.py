"""Tests for the k-means clusterer."""

from src.clustering.kmeans import KMeansClusterer
from src.config import load_config
from src.features.preprocess import FeaturePreprocessor


def _feature_cols():
    cfg = load_config()
    return [c.strip() for c in cfg["clustering"]["features"].split(",")]


def test_kmeans_fit_and_sizes(spark):
    cols = _feature_cols()
    rows = [tuple(1.0 for _ in cols) for _ in range(10)]
    rows += [tuple(100.0 for _ in cols) for _ in range(10)]
    df = spark.createDataFrame(rows, cols)

    features = FeaturePreprocessor(load_config()).assemble(df)

    clusterer = KMeansClusterer(load_config())
    clusterer.k = 2
    clusterer.fit(features)
    predictions = clusterer.transform(features)

    assert predictions.count() == 20
    assert len(clusterer.cluster_sizes()) == 2
    assert sum(clusterer.cluster_sizes()) == 20
