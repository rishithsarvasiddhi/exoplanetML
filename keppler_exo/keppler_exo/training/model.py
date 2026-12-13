"""Model training and evaluation for exoplanet classification."""

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


# Suppress NaN warnings from permutation importance
warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    n_estimators: int = 500
    max_depth: int | None = None
    min_samples_leaf: int = 1
    max_features: float | str = "sqrt"
    class_weight: str | dict | None = "balanced"
    n_jobs: int = -1
    random_state: int = 42


@dataclass
class ModelBundle:
    """Trained model bundle for saving/loading."""
    model: RandomForestClassifier
    features: list[str]
    threshold: float
    params: dict
    trained_on: str  # "augmented data" or "original data + balanced weights"


def check_sklearn_version() -> None:
    """Verify scikit-learn version supports NaN handling (>= 1.4)."""
    version = tuple(map(int, sklearn.__version__.split(".")[:2]))
    if version < (1, 4):
        raise RuntimeError(
            f"scikit-learn {sklearn.__version__} < 1.4. "
            "Run `pip install -U scikit-learn` and restart."
        )


def prepare_data(
    feature_path: str | Path,
    drop_cols: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load features and prepare X, y arrays.

    Args:
        feature_path: Path to parquet feature file
        drop_cols: Columns to drop (default: label, kepid)

    Returns:
        (X, y) arrays
    """
    if drop_cols is None:
        drop_cols = ["label", "kepid"]

    df = pd.read_parquet(feature_path)
    X = df.drop(columns=drop_cols).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    y = df["label"].values
    return X, y


def scores(
    model: RandomForestClassifier,
    X: np.ndarray,
    y: np.ndarray,
    thr: float = 0.5
) -> tuple[dict[str, float], np.ndarray]:
    """
    Compute planet-focused metrics.

    Returns:
        (metrics_dict, predicted_probabilities)
    """
    p = model.predict_proba(X)[:, 1]
    pred = (p >= thr).astype(int)
    return {
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "PR-AUC": average_precision_score(y, p),
        "ROC-AUC": roc_auc_score(y, p),
    }, p


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: TrainingConfig
) -> RandomForestClassifier:
    """Train a Random Forest model."""
    model = RandomForestClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        class_weight=config.class_weight,
        n_jobs=config.n_jobs,
        random_state=config.random_state
    )
    t = time.time()
    model.fit(X_train, y_train)
    print(f"Model trained in {time.time() - t:.0f}s")
    return model


def tune_hyperparameters(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    base_config: TrainingConfig,
    param_grid: dict[str, list] | None = None
) -> TrainingConfig:
    """
    Grid search over hyperparameters using validation PR-AUC.

    Returns:
        Best TrainingConfig
    """
    if param_grid is None:
        param_grid = {
            "max_depth": [None, 20],
            "min_samples_leaf": [1, 3, 5],
            "max_features": ["sqrt", 0.3],
        }

    from itertools import product
    keys, values = zip(*param_grid.items())
    combos = list(product(*values))

    rows = []
    for i, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        t = time.time()
        m = RandomForestClassifier(
            n_estimators=300,
            class_weight=base_config.class_weight,
            n_jobs=base_config.n_jobs,
            random_state=base_config.random_state,
            **params
        ).fit(X_fit, y_fit)
        r, _ = scores(m, X_val, y_val)
        rows.append({**params, **r, "secs": round(time.time() - t)})
        print(f"[{i:2d}/{len(combos)}] {params} → PR-AUC {r['PR-AUC']:.4f} ({rows[-1]['secs']}s)")

    res = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
    print("\nAll settings, best first:")
    print(res.round(4).to_string(index=False))

    best = res.iloc[0]
    return TrainingConfig(
        n_estimators=base_config.n_estimators,
        max_depth=None if pd.isna(best.max_depth) else int(best.max_depth),
        min_samples_leaf=int(best.min_samples_leaf),
        max_features=best.max_features,
        class_weight=base_config.class_weight,
        n_jobs=base_config.n_jobs,
        random_state=base_config.random_state
    )


def find_thresholds(
    p_val: np.ndarray,
    y_val: np.ndarray
) -> tuple[float, float]:
    """
    Find optimal thresholds: best F1 and recall>=90% with best precision.

    Returns:
        (thr_f1, thr_r90)
    """
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    prec, rec = prec[:-1], rec[:-1]  # align with thr
    f1 = 2 * prec * rec / (prec + rec + 1e-12)

    thr_f1 = thr[np.argmax(f1)]

    ok = np.where(rec >= 0.90)[0]
    if len(ok) > 0:
        thr_r90 = thr[ok[np.argmax(prec[ok])]]
    else:
        thr_r90 = thr_f1

    return float(thr_f1), float(thr_r90)


def evaluate_model(
    model: RandomForestClassifier,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float
) -> dict[str, Any]:
    """
    Full model evaluation on validation and test sets.

    Returns:
        Dictionary with all metrics and predictions
    """
    # Validation
    res_val, p_val = scores(model, X_val, y_val, threshold)
    pred_val = (p_val >= threshold).astype(int)

    # Test
    res_test, p_test = scores(model, X_test, y_test, threshold)
    pred_test = (p_test >= threshold).astype(int)

    return {
        "validation": {**res_val, "predictions": pred_val, "probabilities": p_val},
        "test": {**res_test, "predictions": pred_test, "probabilities": p_test},
        "threshold": threshold,
    }


def get_feature_importance(
    model: RandomForestClassifier,
    feature_names: list[str]
) -> tuple[pd.Series, pd.Series]:
    """
    Get built-in and permutation feature importance.

    Returns:
        (builtin_importance, permutation_importance)
    """
    # Built-in
    imp = pd.Series(model.feature_importances_, index=feature_names)

    def group(c: str) -> str:
        if c.startswith("local_"):
            return "local view points (50)"
        if c.startswith("global_"):
            return "global view points (100)"
        if c.startswith("tce_"):
            return "catalog features"
        return "engineered (11)"

    grp = imp.groupby(imp.index.map(group)).sum().sort_values()

    return imp, grp


def save_model(bundle: ModelBundle, path: str | Path) -> None:
    """Save model bundle to disk."""
    joblib.dump(bundle, path, compress=3)
    print(f"Saved model to {path} ({Path(path).stat().st_size / 1e6:.0f} MB)")


def load_model(path: str | Path) -> ModelBundle:
    """Load model bundle from disk."""
    return joblib.load(path)