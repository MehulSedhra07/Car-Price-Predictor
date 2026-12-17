"""Tests for the data, model, and API layers."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from src.config import FEATURES, MODEL_PATH, TARGET
from src.data import load_clean, split_features_target
from src.features import build_preprocessor


@pytest.fixture(scope="module")
def clean_df():
    return load_clean()


def test_dataset_loads_with_expected_schema(clean_df):
    for col in FEATURES + [TARGET]:
        assert col in clean_df.columns
    assert len(clean_df) > 100
    assert clean_df[TARGET].isna().sum() == 0
    assert (clean_df[TARGET] > 0).all()


def test_preprocessor_output_has_no_missing_values(clean_df):
    X, _ = split_features_target(clean_df)
    transformed = build_preprocessor().fit_transform(X)
    frame = pd.DataFrame(transformed)
    assert frame.shape[0] == len(X)
    assert not frame.isna().any().any()
    assert frame.shape[1] > len(FEATURES)  # one-hot expands categoricals


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_predictor_returns_plausible_price():
    from src.predict import CarPricePredictor

    predictor = CarPricePredictor.load()
    defaults = {n: m["default"] for n, m in predictor.feature_metadata.items()}
    price = predictor.predict_one(defaults)
    assert math.isfinite(price)
    assert 0 < price < 200_000


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_luxury_spec_prices_higher_than_economy():
    from src.predict import CarPricePredictor

    predictor = CarPricePredictor.load()
    base = {n: m["default"] for n, m in predictor.feature_metadata.items()}

    economy = {
        **base,
        "engine_size": 98,
        "horsepower": 70,
        "curb_weight": 2200,
        "city_mpg": 35,
        "highway_mpg": 42,
    }
    luxury = {
        **base,
        "engine_size": 300,
        "horsepower": 260,
        "curb_weight": 4200,
        "city_mpg": 14,
        "highway_mpg": 20,
    }
    assert predictor.predict_one(luxury) > predictor.predict_one(economy)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_unseen_category_is_handled_gracefully():
    from src.predict import CarPricePredictor

    predictor = CarPricePredictor.load()
    defaults = {n: m["default"] for n, m in predictor.feature_metadata.items()}
    price = predictor.predict_one({**defaults, "make": "tesla"})
    assert math.isfinite(price)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_predict_api_returns_expected_payload():
    from app.app import app

    client = app.test_client()
    resp = client.post("/api/predict", json={"make": "bmw", "horsepower": 190})
    assert resp.status_code == 200
    body = resp.get_json()
    for key in ("prediction", "low", "high", "model", "mae"):
        assert key in body
    assert body["low"] <= body["prediction"] <= body["high"]


def test_predict_api_rejects_empty_body():
    from app.app import app

    client = app.test_client()
    resp = client.post("/api/predict", json={})
    assert resp.status_code == 400
