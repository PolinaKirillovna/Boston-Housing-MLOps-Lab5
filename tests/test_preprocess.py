"""Tests for feature preprocessing."""

from src.config import load_config
from src.features.preprocess import FeaturePreprocessor, parse_value


def _feature_cols():
    cfg = load_config()
    return [c.strip() for c in cfg["clustering"]["features"].split(",")]


def test_parse_value_valid():
    assert parse_value("3.5") == 3.5
    assert parse_value("0") == 0.0


def test_parse_value_invalid():
    assert parse_value("abc") is None
    assert parse_value(None) is None
    assert parse_value("-1") is None
    assert parse_value("999999") is None


def test_clean_drops_invalid_rows(spark):
    cols = _feature_cols()
    good = tuple("1.0" for _ in cols)
    bad = ("abc",) + tuple("1.0" for _ in cols[1:])
    df = spark.createDataFrame([good, bad], cols)

    cleaned = FeaturePreprocessor(load_config()).clean(df)
    assert cleaned.count() == 1


def test_assemble_produces_features(spark):
    cols = _feature_cols()
    rows = [tuple(float(i + j) for j in range(len(cols))) for i in range(6)]
    df = spark.createDataFrame(rows, cols)

    out = FeaturePreprocessor(load_config()).assemble(df)
    assert "features" in out.columns
    assert out.count() == 6
