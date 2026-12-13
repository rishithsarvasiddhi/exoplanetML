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
pip install -e ".[dev]"
pip install -e ".[viz]"
```

## Quick Start

```bash
python -m keppler_exo run-all
python -m keppler_exo train --reuse-features
python -m keppler_exo evaluate --reuse-features
```

## Pipeline

1. **Preprocessing:** creates global/local/odd/even views for each TCE (Threshold Crossing Event).
2. **Splitting:** creates stratified group train/validation/test splits so a star does not appear in multiple splits.
3. **Augmentation:** balances training classes.
4. **Training:** extracts features and trains the Random Forest classifier.

## Local Streamlit candidate explorer

The optional dashboard searches every unique KIC ID present in the local `kepler_meta.parquet`, rather than restricting the catalogue to IDs in the held-out test split. Opening a KIC displays all its local TCE records, their light-curve views, and the split each record belongs to.

Predictions remain restricted to TCEs in the saved held-out test split. Training and validation records can be inspected but do not expose a Predict button. This preserves the independent test-set boundary; the app does not change splits, retrain the model, or download data.

Install and launch from the project directory:

```bash
python -m pip install -e ".[app]"
streamlit run keppler_exo/streamlit_app/app.py
```

The app expects `outputs/kepler_meta.parquet`, `outputs/kepler_views.npz`, `outputs/kepler_split.npz`, and `outputs/exoplanet_rf.joblib`. Set `KEPLER_EXO_OUTPUT_DIR` if the assets are stored elsewhere.

## Outputs

- `kepler_views.npz` — preprocessed light-curve views
- `kepler_split.npz` — train/validation/test indices
- `kepler_meta.parquet` — TCE metadata
- `exoplanet_rf.joblib` — saved model bundle

## Requirements

Python 3.10+

## License

MIT
