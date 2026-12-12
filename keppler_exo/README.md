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
```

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
- `exoplanet_rf.joblib` - Trained model

## Requirements

- Python 3.10+
- See `requirements.txt` or `pyproject.toml` for dependencies

## License

MIT