"""Load the trained model and make price predictions from raw feature dicts."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .config import FEATURES, MODEL_PATH


class CarPricePredictor:
    """Thin wrapper around the persisted scikit-learn pipeline."""

    def __init__(self, bundle: dict):
        self.pipeline = bundle["pipeline"]
        self.model_name = bundle.get("model_name", "model")
        self.feature_metadata = bundle.get("feature_metadata", {})
        self.metrics = bundle.get("metrics", {})
        self.features = FEATURES

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "CarPricePredictor":
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Model not found at {path}. Train it first with `python -m src.train`."
            )
        return cls(joblib.load(path))

    def predict_one(self, features: dict) -> float:
        """Predict the price for a single car described by a feature mapping."""
        return float(self.predict_many([features])[0])

    def predict_many(self, rows: list[dict]) -> list[float]:
        frame = pd.DataFrame(rows)
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        frame = frame[self.features]
        return [float(p) for p in self.pipeline.predict(frame)]

    @property
    def mae(self) -> float:
        return float(self.metrics.get("cv_results", {})
                     .get(self.model_name, {})
                     .get("mae_mean", 0.0))


@lru_cache(maxsize=1)
def get_predictor(path: str | Path = MODEL_PATH) -> CarPricePredictor:
    """Cached loader so the web app loads the model only once."""
    return CarPricePredictor.load(Path(path))


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Predict a car price.")
    parser.add_argument("--json", type=str, help="JSON object of feature values")
    parser.add_argument(
        "--show-schema", action="store_true", help="Print the expected feature schema"
    )
    args = parser.parse_args()

    predictor = CarPricePredictor.load()
    if args.show_schema:
        print(json.dumps(predictor.feature_metadata, indent=2))
        return

    defaults = {
        name: meta["default"] for name, meta in predictor.feature_metadata.items()
    }
    if args.json:
        defaults.update(json.loads(args.json))
    price = predictor.predict_one(defaults)
    print(f"Predicted price: ${price:,.0f} (± ${predictor.mae:,.0f} typical error)")
    print(f"Model: {predictor.model_name}")


if __name__ == "__main__":
    _cli()
