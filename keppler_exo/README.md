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

# Optional: train a controlled 162-feature model with tce_period added explicitly
# This first run re-extracts feature Parquet files from the existing views/metadata.
python -m keppler_exo train --include-period-feature

# Then evaluate the saved bundle using the newly generated cached features
python -m keppler_exo evaluate --reuse-features

# Optional: include all catalog predictors for a separate comparison
python -m keppler_exo train --include-catalog-features
```

### Controlled orbital-period comparison

After generating the 162-feature cache with `--include-period-feature`, compare the 161-feature baseline and 162-feature variant without overwriting the saved production model:

```bash
python -m keppler_exo compare-period-feature
```

The comparison trains both variants with the same training rows, augmentation, Random Forest settings, and random seed. Each model's F1 threshold is selected using validation predictions only. It reports held-out test metrics at each model's selected threshold and again at the shared baseline validation threshold, plus confusion counts and original PC/AFP/NTP breakdowns. Reports are written to `outputs/period_feature_comparison/`; the command does not replace `exoplanet_rf.joblib`. The test split is used only for final reporting, never threshold selection.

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

Use the same feature options that were used to generate the cached files. Cached feature files are read-only. The mode trains a new Random Forest, selects its threshold using validation data, reports test metrics, calculates feature-group importance, and saves the model bundle. Since cached Parquet files contain binary labels only, the original PC/AFP/NTP class breakdown is not printed in this mode.

The optional `--include-period-feature` adds only `tce_period` to the default 161 light-curve features (162 total). It is deliberately separate from `--include-catalog-features`, which adds all 11 catalog predictors. For the first period-feature experiment, run `python -m keppler_exo train --include-period-feature` **without** `--reuse-features`: this regenerates the feature Parquet files from the existing views, split, metadata, and augmentation NPZ, but does not re-download data or regenerate light curves/splits/augmentation. It overwrites the feature Parquet files and default model output, so back up `outputs/` first if you want to preserve the baseline artifacts. Afterward, `python -m keppler_exo evaluate --reuse-features` evaluates that saved model. The saved bundle records its exact feature list, allowing evaluation and Streamlit prediction to reconstruct the 162-feature schema automatically.

## Pipeline Steps

1. **Preprocessing** (`preprocess.py`): Downloads Kepler light curves from HuggingFace, cleans them, and creates global/local/odd/even views for each TCE (Threshold Crossing Event).
2. **Splitting** (`split.py`): Creates stratified group splits ensuring no star appears in multiple splits (prevents data leakage).
3. **Augmentation** (`augment.py`): Balances classes by shifting and adding noise to positive samples. Time-reversal flipping is disabled by default because transit asymmetry may carry physical information; enable it explicitly with `--flip-prob` only after validating that assumption.
4. **Training** (`train.py`): Extracts 161 light-curve-derived features by default, trains a Random Forest classifier, and evaluates on the test set. Catalog predictors remain opt-in. The individually selectable `tce_period` feature can be tested with `--include-period-feature`; all 11 catalog predictors can be included with `--include-catalog-features`.

## Configuration

All settings are managed via `keppler_exo.configs.settings` using Pydantic Settings. Override with environment variables:

```bash
export KEPLER_EXO_N_ESTIMATORS=500
export KEPLER_EXO_MAX_DEPTH=20
export KEPLER_EXO_OUTPUT_DIR=/custom/output
```

## Local Streamlit candidate explorer

The optional dashboard lists only unique KIC IDs represented in the saved held-out test split. Opening a KIC displays only that star's test-set TCE records and their light-curve views; training and validation records are excluded from both the catalogue and detail pages. Each displayed TCE can be evaluated independently with the saved model. The app uses local assets only and does not retrain the model or download data.

Install the app extra from the project directory:

```bash
python -m pip install -e ".[app]"
```

Start the dashboard from the same project directory:

```bash
streamlit run keppler_exo/streamlit_app/app.py
```

The app expects `outputs/kepler_meta.parquet`, `outputs/kepler_views.npz`, `outputs/kepler_split.npz`, and `outputs/exoplanet_rf.joblib`. Set `KEPLER_EXO_OUTPUT_DIR` if your local assets are stored elsewhere. The model's binary planet/non-planet prediction is displayed separately from the original PC/AFP/NTP catalog label. The catalogue and detail pages are restricted to KIC IDs and TCEs in the saved test split.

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


### Four-feature catalog ablation experiment

To compare the four selected catalog predictors against the period-only model, run from the package directory:

```bash
python -m keppler_exo.scripts.compare_catalog_features
```

The experiment compares period-only, each of `tce_duration`, `tce_depth`, `tce_model_snr`, and `tce_num_transits) individually, and all four together. All variants use the same split, training data (including the existing augmentation file when present), Random Forest settings, and random seed. Thresholds are selected on validation data; test metrics are reported both at each model's own validation-selected threshold and at the shared period-only validation threshold. The test split is not used for feature or threshold selection.

The script also writes a train-only missingness/unique-value/mutual-information audit. Mutual information is a univariate association measure, not proof of leakage or causality. Reports are saved under `outputs/catalog_feature_comparison/`. This is a read-only experiment with respect to the saved model and cached feature Parquet files: it does not overwrite `exoplanet_rf.joblib`, `features_*.parquet`, or the underlying views/split/metadata/augmentation artifacts.


### Remaining catalog-feature ablation experiment

After the four-feature catalog ablation, compare the six remaining catalog predictors on top of the period + four-feature baseline:

```bash
python -m keppler_exo.scripts.compare_remaining_catalog_features
```

The baseline contains the 161 light-curve features, `tce_period`, `tce_duration`, `tce_depth`, `tce_model_snr`, and `tce_num_transits`. The experiment tests each remaining predictor (`tce_max_mult_ev`, `tce_impact`, `tce_prad`, `tce_steff`, `tce_slogg`, and `tce_sradius`) individually, plus all six together. It uses the same split, training data (including the existing augmentation file when present), Random Forest settings, and random seed. Thresholds are selected on validation data; test metrics are reported at each variant's own validation-selected threshold and at the shared period-plus-four validation threshold.

A train-only missingness/unique-value/mutual-information audit is also written. Mutual information is a univariate association measure, not proof of leakage or causality. Reports are saved under `outputs/remaining_catalog_feature_comparison/`. This is a read-only experiment with respect to the saved model and cached feature Parquet files: it does not overwrite `exoplanet_rf.joblib`, `features_*.parquet`, or the underlying views/split/metadata/augmentation artifacts.
