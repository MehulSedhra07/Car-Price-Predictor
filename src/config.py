"""Central configuration: paths, feature schema, and constants."""
from __future__ import annotations

from pathlib import Path

# --- Paths ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "automobile.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "car_price_model.joblib"
REPORTS_DIR = ROOT_DIR / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- Dataset -------------------------------------------------------------
# Source: UCI Machine Learning Repository, "Automobile" data set.
# https://archive.ics.uci.edu/ml/datasets/automobile
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data"
)
RAW_COLUMNS = [
    "symboling",
    "normalized_losses",
    "make",
    "fuel_type",
    "aspiration",
    "num_of_doors",
    "body_style",
    "drive_wheels",
    "engine_location",
    "wheel_base",
    "length",
    "width",
    "height",
    "curb_weight",
    "engine_type",
    "num_of_cylinders",
    "engine_size",
    "fuel_system",
    "bore",
    "stroke",
    "compression_ratio",
    "horsepower",
    "peak_rpm",
    "city_mpg",
    "highway_mpg",
    "price",
]
TARGET = "price"
MISSING_TOKEN = "?"

NUMERIC_FEATURES = [
    "symboling",
    "normalized_losses",
    "wheel_base",
    "length",
    "width",
    "height",
    "curb_weight",
    "engine_size",
    "bore",
    "stroke",
    "compression_ratio",
    "horsepower",
    "peak_rpm",
    "city_mpg",
    "highway_mpg",
]

CATEGORICAL_FEATURES = [
    "make",
    "fuel_type",
    "aspiration",
    "num_of_doors",
    "body_style",
    "drive_wheels",
    "engine_location",
    "engine_type",
    "num_of_cylinders",
    "fuel_system",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Human-readable labels + helper hints used by the web UI.
FEATURE_META: dict[str, dict[str, str]] = {
    "make": {"label": "Make", "group": "Identity"},
    "symboling": {"label": "Symboling (risk rating)", "group": "Identity"},
    "normalized_losses": {
        "label": "Normalized losses",
        "group": "Insurance",
        "help": "Average loss payment per insured vehicle year",
    },
    "fuel_type": {"label": "Fuel type", "group": "Engine"},
    "aspiration": {"label": "Aspiration", "group": "Engine"},
    "num_of_doors": {"label": "Number of doors", "group": "Body"},
    "body_style": {"label": "Body style", "group": "Body"},
    "drive_wheels": {"label": "Drive wheels", "group": "Body"},
    "engine_location": {"label": "Engine location", "group": "Engine"},
    "engine_type": {"label": "Engine type", "group": "Engine"},
    "num_of_cylinders": {"label": "Number of cylinders", "group": "Engine"},
    "fuel_system": {"label": "Fuel system", "group": "Engine"},
    "wheel_base": {"label": "Wheel base", "group": "Dimensions", "unit": "in"},
    "length": {"label": "Length", "group": "Dimensions", "unit": "in"},
    "width": {"label": "Width", "group": "Dimensions", "unit": "in"},
    "height": {"label": "Height", "group": "Dimensions", "unit": "in"},
    "curb_weight": {"label": "Curb weight", "group": "Dimensions", "unit": "lb"},
    "engine_size": {"label": "Engine size", "group": "Engine", "unit": "cc"},
    "bore": {"label": "Bore", "group": "Engine", "unit": "in"},
    "stroke": {"label": "Stroke", "group": "Engine", "unit": "in"},
    "compression_ratio": {"label": "Compression ratio", "group": "Engine"},
    "horsepower": {"label": "Horsepower", "group": "Engine", "unit": "hp"},
    "peak_rpm": {"label": "Peak RPM", "group": "Engine", "unit": "rpm"},
    "city_mpg": {"label": "City MPG", "group": "Efficiency", "unit": "mpg"},
    "highway_mpg": {"label": "Highway MPG", "group": "Efficiency", "unit": "mpg"},
    "price": {"label": "Price", "group": "Target", "unit": "USD"},
}

RANDOM_STATE = 42
CV_FOLDS = 5
