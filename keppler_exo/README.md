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
├── training/           # ML training
│   ├── features.py     # Feature engineering
│   └── model.py        # Random Forest training & evaluation
├── configs/            # Configuration management
├── scripts/            # Pipeline command entry points
└── __main__.py         # Unified CLI entry point
```

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

### Using the unified CLI

```bash
# Run the complete pipeline
python -m keppler_exo run-all

# Run individual steps
python -m keppler_exo preprocess --limit 100
python -m keppler_exo split
python -m keppler_exo augment
python -m keppler_exo train --tune

# Re-train and evaluate using existing features_*.parquet files.
# This skips loading views/metadata and skips feature extraction.
python -m keppler_exo train --reuse-features

# Optional: tune hyperparameters while reusing cached features
python -m keppler_exo train --reuse-features --tune

# Optional: include catalog predictors (must match how cached features were generated)
python -m keppler_exo train --reuse-features --include-catalog-features
```

### Using individual scripts

```bash
python -m keppler_exo.scripts.train --reuse-features
```

The cached-feature mode requires `features_train.parquet`, `features_val.parquet`, and `features_test.parquet` in the selected features directory. It also uses `features_train_aug.parquet` when present. All files must have matching feature columns and binary labels. Use the same catalog-feature option that was used when the cached files were created. Missing or incompatible files produce a clear error instead of silently extracting or mixing features.

The mode trains a new Random Forest, selects its classification threshold using validation data, reports test precision, recall, F1, PR-AUC and ROC-AUC, and saves the model bundle. It does not modify cached feature files.

## Pipeline Steps

1. **Preprocessing**: Downloads and processes light curves into global/local/odd/even views.
2. **Splitting**: Creates stratified group train/validation/test splits.
3. **Augmentation**: Balances the training classes. Time-reversal flipping is disabled by default.
4. **Feature extraction and training**: Extracts light-curve features, trains a Random Forest, and evaluates it.
5. **Cached-feature training**: Optionally skips steps 1–4's feature preparation and trains/evaluates from saved Parquet features using `--reuse-features`.

Catalog predictors are excluded by default because some may encode information correlated with the target; compare them separately with `--include-catalog-features` and verify that they would be available at prediction time.

## Outputs

All outputs are saved to `outputs/` by default:
- `kepler_views.npz` - Preprocessed views
- `kepler_split.npz` - Train/validation/test indices
- `kepler_meta.parquet` - TCE metadata
- `kepler_train_aug.npz` - Augmented training data
- `features_*.parquet` - Extracted features
- `exoplanet_rf.joblib` - Trained model bundle

## Requirements

- Python 3.10+
- See `requirements.txt` or `pyproject.toml` for dependencies

## License

MIT
