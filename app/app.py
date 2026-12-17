"""Flask web app: interactive car price appraisal backed by the trained model."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running as `python app/app.py` from the project root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, render_template, request  # noqa: E402

from src.predict import get_predictor  # noqa: E402

app = Flask(__name__)


@app.get("/")
def index():
    predictor = get_predictor()
    return render_template(
        "index.html",
        metadata=predictor.feature_metadata,
        metrics=predictor.metrics,
        model_name=predictor.model_name,
    )


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/api/metadata")
def api_metadata():
    predictor = get_predictor()
    return jsonify(
        metadata=predictor.feature_metadata,
        metrics=predictor.metrics,
        model_name=predictor.model_name,
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    if not payload or not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON object of feature values."), 400

    predictor = get_predictor()
    features: dict = {}
    try:
        for name, meta in predictor.feature_metadata.items():
            raw = payload.get(name, meta.get("default"))
            if raw is None or raw == "":
                raw = meta.get("default")
            if meta["type"] == "numeric":
                features[name] = float(raw)
            else:
                features[name] = str(raw)
    except (TypeError, ValueError) as exc:
        return jsonify(error=f"Invalid feature value: {exc}"), 400

    price = predictor.predict_one(features)
    mae = predictor.mae
    return jsonify(
        prediction=round(price, 2),
        low=round(max(price - mae, 0), 2),
        high=round(price + mae, 2),
        model=predictor.model_name,
        mae=round(mae, 2),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=12000, debug=False)
