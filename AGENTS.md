# AGENTS.md

Repository-specific guidance for AI agents working on this project.

## What this is

An end-to-end car price predictor: a scikit-learn pipeline trained on the UCI
Automobile dataset, a Flask JSON API, and a custom single-page appraisal UI.
No JS build step — the front-end is plain HTML/CSS/JS served by Flask.

## Commands

```bash
pip install -r requirements.txt        # runtime deps
pip install -r requirements-dev.txt    # + pytest
python -m src.train                     # train, select best model, write models/ + reports/
python app/app.py                       # serve on http://0.0.0.0:12000
python -m pytest -q                     # run tests (needs a trained model for some)
python -m src.predict --json '{"horsepower": 190}'
```

## Architecture / data flow

- `src/config.py` — single source of truth: paths, `NUMERIC_FEATURES`,
  `CATEGORICAL_FEATURES`, `TARGET`, UI labels (`FEATURE_META`), random seed.
- `src/data.py` — loads `data/raw/automobile.csv` (`?` → NaN), drops rows with
  no price, coerces dtypes.
- `src/features.py` — `build_preprocessor()` returns the `ColumnTransformer`
  (impute + encode + scale) shared by all models and by inference.
- `src/train.py` — cross-validates Ridge (log target), RandomForest,
  GradientBoosting; fits the best on all data; persists a bundle
  `{pipeline, model_name, feature_metadata, metrics, ...}` to
  `models/car_price_model.joblib` and `reports/metrics.json`; writes plots.
- `src/predict.py` — `CarPricePredictor` wrapper + cached `get_predictor()`.
- `app/app.py` — Flask routes: `/`, `/health`, `/api/metadata`, `/api/predict`.
  The UI form is generated client-side from `feature_metadata`.

## Conventions & gotchas

- **Categorical dtype must stay `object`.** Do not cast categorical columns to
  pandas' nullable `StringDtype`; `pd.NA` makes scikit-learn's `SimpleImputer`
  raise "boolean value of NA is ambiguous". See `src/data.py::load_raw`.
- **`tojson` sorts keys.** Flask's Jinja `tojson` serialises with
  `sort_keys=True`, so `feature_metadata` arrives in the browser alphabetically.
  The visual group order is enforced in `app/static/app.js` via `GROUP_ORDER`;
  fields within a group appear alphabetically (intentional).
- **Retrain after schema changes.** Editing `FEATURES`/`FEATURE_META` in
  `config.py` requires `python -m src.train`; the app reads metadata from the
  saved model bundle, not from config directly.
- **Generated artifacts are gitignored** (`models/*.joblib`, `reports/`). A fresh
  clone must run `python -m src.train` before `app/app.py` will start.
- **Port 12000** is the expected dev port; `app.run(host="0.0.0.0", port=12000)`.
- **Dataset is committed** at `data/raw/automobile.csv`; deleting it triggers a
  re-download from UCI in `src/data.py::ensure_dataset`.
- Predictions are point estimates; the UI shows a ± MAE band using the best
  model's CV MAE (`predictor.mae`).

## Testing notes

`conftest.py` puts the project root on `sys.path`. Model-dependent tests are
skipped automatically when `models/car_price_model.joblib` is absent, so the
suite stays green before the first training run.
