"""Train, evaluate, and persist the car price model.

Usage:
    python -m src.train
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

from .config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    FEATURE_META,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
)
from .data import load_clean, split_features_target
from .features import build_preprocessor


def candidate_models() -> dict[str, object]:
    """Return the estimators compared during model selection.

    Ridge is wrapped in a log-target transform because car prices are
    right-skewed; the wrapper inverse-transforms predictions, so all metrics are
    reported on the original dollar scale.
    """
    ridge = TransformedTargetRegressor(
        regressor=Ridge(alpha=10.0),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return {
        "RidgeRegression": ridge,
        "RandomForest": RandomForestRegressor(
            n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def _to_python(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def cross_validate_models(X: pd.DataFrame, y: pd.Series) -> dict[str, dict]:
    """Run k-fold CV for every candidate and return mean/std metrics."""
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    }
    results: dict[str, dict] = {}
    for name, estimator in candidate_models().items():
        scores = cross_validate(
            build_pipeline(estimator), X, y, cv=cv, scoring=scoring, n_jobs=-1
        )
        results[name] = {
            "r2_mean": float(scores["test_r2"].mean()),
            "r2_std": float(scores["test_r2"].std()),
            "mae_mean": float(-scores["test_mae"].mean()),
            "mae_std": float(scores["test_mae"].std()),
            "rmse_mean": float(-scores["test_rmse"].mean()),
            "rmse_std": float(scores["test_rmse"].std()),
        }
    return results


def feature_metadata(df: pd.DataFrame) -> dict[str, dict]:
    """Capture dropdown options and numeric ranges for the web UI."""
    meta: dict[str, dict] = {}
    for col in CATEGORICAL_FEATURES:
        options = sorted(v for v in df[col].dropna().unique().tolist())
        meta[col] = {
            "type": "categorical",
            "label": FEATURE_META.get(col, {}).get("label", col),
            "group": FEATURE_META.get(col, {}).get("group", "Other"),
            "options": options,
            "default": options[0] if options else None,
        }
    for col in NUMERIC_FEATURES:
        series = df[col].dropna()
        meta[col] = {
            "type": "numeric",
            "label": FEATURE_META.get(col, {}).get("label", col),
            "group": FEATURE_META.get(col, {}).get("group", "Other"),
            "unit": FEATURE_META.get(col, {}).get("unit", ""),
            "help": FEATURE_META.get(col, {}).get("help", ""),
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "default": float(series.median()),
        }
    return meta


def _save_figures(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, metrics: dict) -> None:
    """Persist diagnostic plots. Silently skips if matplotlib is unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    preds = pipeline.predict(X)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, preds, alpha=0.6, edgecolor="k", linewidth=0.3)
    lims = [min(y.min(), preds.min()), max(y.max(), preds.max())]
    ax.plot(lims, lims, "--", color="crimson", label="Perfect prediction")
    ax.set_xlabel("Actual price (USD)")
    ax.set_ylabel("Predicted price (USD)")
    ax.set_title("Predicted vs. Actual (training fit)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predicted_vs_actual.png", dpi=130)
    plt.close(fig)

    residuals = y - preds
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(residuals, bins=25, edgecolor="k", alpha=0.8)
    ax.axvline(0, color="crimson", linestyle="--")
    ax.set_xlabel("Residual (actual - predicted)")
    ax.set_ylabel("Count")
    ax.set_title("Residual distribution")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals.png", dpi=130)
    plt.close(fig)

    names = list(metrics.keys())
    r2 = [metrics[n]["r2_mean"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(names, r2, color="#4f46e5")
    ax.set_ylabel("CV R² (higher is better)")
    ax.set_title("Model comparison")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=130)
    plt.close(fig)


def train() -> dict:
    """Run the full training routine and persist model, metrics, and figures."""
    df = load_clean()
    X, y = split_features_target(df)
    print(f"Training on {len(X)} rows, {X.shape[1]} features.")

    comparison = cross_validate_models(X, y)
    print("\nCross-validated performance (mean ± std):")
    for name, m in sorted(comparison.items(), key=lambda kv: -kv[1]["r2_mean"]):
        print(
            f"  {name:18s} R2={m['r2_mean']:.3f}±{m['r2_std']:.3f}  "
            f"MAE=${m['mae_mean']:,.0f}  RMSE=${m['rmse_mean']:,.0f}"
        )

    best_name = max(comparison, key=lambda n: comparison[n]["r2_mean"])
    best_estimator = candidate_models()[best_name]
    pipeline = build_pipeline(best_estimator)
    pipeline.fit(X, y)
    print(f"\nSelected best model: {best_name}")

    train_metrics = {
        "r2": float(pipeline.score(X, y)),
        "mae": float(np.mean(np.abs(y - pipeline.predict(X)))),
        "rmse": float(np.sqrt(np.mean((y - pipeline.predict(X)) ** 2))),
    }

    _save_figures(pipeline, X, y, comparison)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "dataset": "UCI Automobile",
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "cv_folds": CV_FOLDS,
        "target": TARGET,
        "best_model": best_name,
        "selection_metric": "cv_r2_mean",
        "cv_results": comparison,
        "train_fit": train_metrics,
        "target_stats": {
            "min": float(y.min()),
            "max": float(y.max()),
            "median": float(y.median()),
            "mean": float(y.mean()),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "model_name": best_name,
        "target": TARGET,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_metadata": feature_metadata(df),
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train()
