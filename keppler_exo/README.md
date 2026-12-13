# Kepler Exoplanet Detection

A clean, modular pipeline for detecting exoplanets from Kepler/TESS light curve data using machine learning.

## Project Structure

```
keppler_exo/
├── preprocessing/       # Light curve processing
│   ├── __init__.py
│   ├── lightcurve.py   # Core processing functions
│   └── io.py           # Data I/O (HuggingFace, shards, catalogs)
├── splitting/          # Train/val/test split creation
│   ├── __init__.py
│   └── splitter.py     # StratifiedGroupKFold splitting
├── augmentation/       # Data augmentation for class balancing
│   ├── __init__.py
│   └── augment.py      # Flipping, shifting, noise injection
├── training/           # ML model training
│   ├── __init__.py
│   ├── features.py     # Feature engineering
│   └── model.py        # Random Forest training & evaluation
├── configs/            # Configuration management
│   ├── __init__.py
│   └── settings.py     # Pydantic Settings
├── scripts/            # CLI entry points
│   ├── preprocess.py
│   ├── split.py
│   ├── augment.py
│   └── train.py
└── __main__.py         # Unified CLI entry point
```

## Installation

```bash
# From source
pip install -e .

# Or with dev dependencies
pip install -e ".[dev]"

# With visualization
pip install -e ".[viz]"
```

## Quick Start

### Using the unified CLI

```bash
# Run full pipeline
python -m keppler_exo run-all

# Run individual steps
python -m keppler_exo preprocess --limit 100
python -m keppler_exo split
python -m keppler_exo augment
python -m keppler_exo train --tune

# Re-train and evaluate from cached feature Parquet files
python -m keppler_exo train --reuse-features

# Optional: tune hyperparameters while reusing cached features
python -m keppler_exo train --reuse-features --tune

# Optional: include catalog predictors (must match cached feature generation)
python -m keppler_exo train --reuse-features --include-catalog-features

# Optional: include catalog predictors for a separate comparison
python -m keppler_exo train --include-catalog-features
```

### Using individual scripts

```bash
# Preprocess light curves
python -m keppler_exo.scripts.preprocess --limit 100

# Create train/val/test splits
python -m keppler_exo.scripts.split

# Augment training data
python -m keppler_exo.scripts.augment

# Train model
python -m keppler_exo.scripts.train --tune

# Train from cached features without re-extracting
python -m keppler_exo.scripts.train --reuse-features
```

### Cached-feature training

The `--reuse-features` option loads `features_train.parquet`, `features_val.parquet`, and `features_test.parquet` from `outputs/` (or the directory passed with `--features-dir`). If `features_train_aug.parquet` is present, it is used as the training set. This mode skips loading light-curve views and metadata and skips feature extraction. It validates required columns, binary labels, both classes in validation/test, and matching feature schemas before training.

Use the same `--include-catalog-features` setting that was used to generate the cached files. Cached feature files are read-only. The mode trains a new Random Forest, selects its threshold using validation data, reports test metrics, calculates feature-group importance, and saves the model bundle. Since cached Parquet files contain binary labels only, the original PC/AFP/NTP class breakdown is not printed in this mode.

## Pipeline Steps

1. **Preprocessing** (`preprocess.py`): Downloads Kepler light curves from HuggingFace, cleans them, and creates global/local/odd/even views for each TCE (Threshold Crossing Event).
2. **Splitting** (`split.py`): Creates stratified group splits ensuring no star appears in multiple splits (prevents data leakage).
3. **Augmentation** (`augment.py`): Balances classes by shifting and adding noise to positive samples. Time-reversal flipping is disabled by default because transit asymmetry may carry physical information; enable it explicitly with `--flip-prob` only after validating that assumption.
4. **Training** (`train.py`): Extracts 161 light-curve-derived features by default, trains a Random Forest classifier, and evaluates on the test set. Eleven catalog predictors are excluded by default because some may encode information correlated with the target; compare them separately with `--include-catalog-features` and verify that they would be available at prediction time.

## Configuration

All settings are managed via `keppler_exo.configs.settings` using Pydantic Settings. Override with environment variables:

```bash
export KEPLER_EXO_N_ESTIMATORS=500
export KEPLER_EXO_MAX_DEPTH=20
export KEPLER_EXO_OUTPUT_DIR=/custom/output
```

## Local Streamlit candidate explorer

The optional dashboard searches every unique KIC ID present in the local `kepler_meta.parquet`, rather than restricting the catalogue to IDs in the held-out test split. Opening a KIC displays all its local TCE records, their light-curve views, and the split each record belongs to. Predictions remain restricted to TCEs in the saved held-out test split; training and validation records can be inspected but do not expose a Predict button. This preserves the independent test-set boundary. The app uses local assets only and does not retrain the model or download data.

Install the app extra from the project directory:

```bash
python -m pip install -e ".[app]"
```

Start the dashboard from the same project directory:

```bash
streamlit run keppler_exo/streamlit_app/app.py
```

The app expects `outputs/kepler_meta.parquet`, `outputs/kepler_views.npz`, `outputs/kepler_split.npz`, and `outputs/exoplanet_rf.joblib`. Set `KEPLER_EXO_OUTPUT_DIR` if your local assets are stored elsewhere. The model's binary planet/non-planet prediction is displayed separately from the original PC/AFP/NTP catalog label. The catalogue lists unique KIC IDs, while predictions are made independently for each associated TCE in the saved test split.

## Docker

```bash
# Build
docker build -t keppler_exo .

# Run
docker run --rm -v $(pwd)/outputs:/app/outputs keppler_exo run-all
```

## Outputs

All outputs are saved to `outputs/` by default:
- `kepler_views.npz` - Preprocessed views
- `kepler_split.npz` - Train/val/test indices
- `kepler_meta.parquet` - TCE metadata
- `kepler_train_aug.npz` - Augmented training data
- `features_*.parquet` - Extracted features
- `exoplanet_rf.joblib` - Trained model bundle

## Requirements

- Python 3.10+
- See `requirements.txt` or `pyproject.toml` for dependencies

## License

MIT


### Model evaluation and visualizations

Install the optional plotting dependencies if needed:

```bash
pip install -e ".[viz]"
```

Evaluate the saved model using cached test features (no feature extraction):

```bash
python -m keppler_exo evaluate --reuse-features
```

Or invoke the script directly:

```bash
python -m keppler_exo.scripts.evaluate --reuse-features
```

The evaluation command uses the feature list stored in the model bundle and checks that the test feature schema matches it. It writes confusion matrices, a classification report, ROC and precision-recall curves, prediction-probability distribution, original PC/AFP/NTP breakdown (PNG and CSV), and summary metrics to `outputs/evaluation/`. It requires the original views and split files to produce the three-class breakdown. Use `--model`, `--features-dir`, `--views`, `--split`, `--meta`, and `--output-dir` to override the default paths.
