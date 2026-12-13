"""Controlled ablation of the six remaining Kepler TCE catalog features.

Run from the package directory:
    python -m keppler_exo.scripts.compare_remaining_catalog_features

The baseline is the period + four-feature model from the preceding experiment.
This script reads existing views/splits/metadata and optional augmentation,
trains models in memory, and writes reports only. It never saves or replaces
the production model bundle or cached feature Parquet files.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from keppler_exo.configs import get_settings
from keppler_exo.training import (
    TrainingConfig,
    extract_features,
    find_thresholds,
    get_feature_columns,
    scores,
    train_model,
)
from keppler_exo.scripts.train import load_original_test_labels


BASE_CATALOG_FEATURES = [
    "tce_duration",
    "tce_depth",
    "tce_model_snr",
    "tce_num_transits",
]
REMAINING_FEATURES = [
    "tce_max_mult_ev",
    "tce_impact",
    "tce_prad",
    "tce_steff",
    "tce_slogg",
    "tce_sradius",
]
VARIANTS = {
    "period_plus_four": [],
    **{
        f"period_plus_four_{feature.removeprefix('tce_')}": [feature]
        for feature in REMAINING_FEATURES
    },
    "period_plus_all_ten": REMAINING_FEATURES,
}


def _extract(
    views: dict[str, np.ndarray],
    indices: np.ndarray,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Extract catalog features once; variants select columns later."""
    frame = extract_features(
        views["global_view"][indices],
        views["local_view"][indices],
        views["odd_view"][indices],
        views["even_view"][indices],
        meta=metadata.iloc[indices].reset_index(drop=True),
        include_catalog=True,
    )
    frame["label"] = views["binary_labels"][indices]
    frame["kepid"] = views["kepid"][indices]
    return frame


def _metrics(name: str, y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "model": name,
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _feature_audit(train_frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize missingness and train-only univariate MI."""
    X = train_frame[REMAINING_FEATURES].replace([np.inf, -np.inf], np.nan)
    y = train_frame["label"].to_numpy()
    rows = []
    for column in REMAINING_FEATURES:
        values = X[column]
        valid = values.notna().to_numpy()
        mi = float("nan")
        if valid.sum() > 2 and np.unique(y[valid]).size == 2:
            mi = float(mutual_info_classif(
                values[valid].to_numpy().reshape(-1, 1),
                y[valid],
                discrete_features=False,
                random_state=42,
            )[0])
        rows.append({
            "feature": column,
            "missing_count_train": int(values.isna().sum()),
            "missing_rate_train": float(values.isna().mean()),
            "mutual_information_train_only": mi,
            "unique_values_train": int(values.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def run_experiment(
    output_dir: Path = Path("outputs/remaining_catalog_feature_comparison"),
    views_path: Path = Path("outputs/kepler_views.npz"),
    split_path: Path = Path("outputs/kepler_split.npz"),
    metadata_path: Path = Path("outputs/kepler_meta.parquet"),
    augmentation_path: Path = Path("outputs/kepler_train_aug.npz"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train eight controlled variants and write validation/test reports."""
    with np.load(views_path) as source:
        views = {key: source[key] for key in (
            "global_view", "local_view", "odd_view", "even_view", "kepid", "label"
        )}
    with np.load(split_path) as split:
        train_indices, val_indices, test_indices = (
            split["train"], split["val"], split["test"]
        )
        binary_labels = split["y"]
    views["binary_labels"] = binary_labels
    metadata = pd.read_parquet(metadata_path)

    train_frame = _extract(views, train_indices, metadata)
    val_frame = _extract(views, val_indices, metadata)
    test_frame = _extract(views, test_indices, metadata)
    original_test_labels = load_original_test_labels(
        views_path, split_path, test_frame
    )

    if augmentation_path.is_file():
        with np.load(augmentation_path) as augmented:
            augmented_frame = extract_features(
                augmented["global_view"], augmented["local_view"],
                augmented["odd_view"], augmented["even_view"],
                meta=metadata.iloc[augmented["source_row"]].reset_index(drop=True),
                include_catalog=True,
            )
            augmented_frame["label"] = augmented["y"]
            fit_frame = augmented_frame
    else:
        fit_frame = train_frame

    base_columns = (
        get_feature_columns(include_period_feature=True) + BASE_CATALOG_FEATURES
    )
    settings = get_settings()
    config = TrainingConfig(
        n_estimators=settings.n_estimators,
        max_depth=settings.max_depth,
        min_samples_leaf=settings.min_samples_leaf,
        max_features=settings.max_features,
        class_weight=None if augmentation_path.is_file() else "balanced",
        n_jobs=-1,
        random_state=settings.random_state,
    )

    trained = {}
    validation_thresholds = {}
    test_labels = test_frame["label"].to_numpy()
    for name, extra_columns in VARIANTS.items():
        columns = base_columns + extra_columns
        X_fit = fit_frame[columns].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        X_val = val_frame[columns].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        X_test = test_frame[columns].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        y_fit = fit_frame["label"].to_numpy()
        y_val = val_frame["label"].to_numpy()

        print(f"Training {name} ({len(columns)} features)...")
        model = train_model(X_fit, y_fit, config)
        _, val_probability = scores(model, X_val, y_val)
        threshold, _ = find_thresholds(val_probability, y_val)
        _, test_probability = scores(model, X_test, test_labels)
        trained[name] = test_probability
        validation_thresholds[name] = threshold
        print(f"Validation-selected F1 threshold: {threshold:.4f}")

    baseline_threshold = validation_thresholds["period_plus_four"]
    selected_rows, shared_rows, class_rows = [], [], []
    class_names = {0: "PC", 1: "AFP", 2: "NTP"}
    for name, probability in trained.items():
        selected_threshold = validation_thresholds[name]
        selected_prediction = (probability >= selected_threshold).astype(int)
        shared_prediction = (probability >= baseline_threshold).astype(int)
        selected_rows.append(_metrics(name, test_labels, probability, selected_threshold))
        shared_rows.append(_metrics(name, test_labels, probability, baseline_threshold))
        for code, label in class_names.items():
            mask = original_test_labels == code
            if mask.any():
                count = int(mask.sum())
                class_rows.append({
                    "model": name,
                    "threshold_policy": "own_validation_threshold",
                    "original_class": label,
                    "total": count,
                    "predicted_planet": int(selected_prediction[mask].sum()),
                    "rate_percent": float(100 * selected_prediction[mask].mean()),
                })
                class_rows.append({
                    "model": name,
                    "threshold_policy": "shared_period_plus_four_threshold",
                    "original_class": label,
                    "total": count,
                    "predicted_planet": int(shared_prediction[mask].sum()),
                    "rate_percent": float(100 * shared_prediction[mask].mean()),
                })

    selected = pd.DataFrame(selected_rows)
    shared = pd.DataFrame(shared_rows)
    classes = pd.DataFrame(class_rows)
    audit = _feature_audit(train_frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_dir / "metrics_validation_selected_thresholds.csv", index=False)
    shared.to_csv(output_dir / "metrics_shared_baseline_threshold.csv", index=False)
    classes.to_csv(output_dir / "original_class_breakdown.csv", index=False)
    audit.to_csv(output_dir / "feature_audit_train_only.csv", index=False)
    protocol = {
        "variants": VARIANTS,
        "base_features": (
            "161 light-curve features, tce_period, and "
            + ", ".join(BASE_CATALOG_FEATURES)
        ),
        "training": "same rows, augmentation, Random Forest settings, and random seed",
        "threshold_selection": "F1 optimized on validation data independently per variant",
        "shared_threshold": {
            "source": "period_plus_four validation-selected threshold",
            "value": float(baseline_threshold),
        },
        "test_set_used_for_final_metrics_only": True,
        "mutual_information": (
            "computed on original training rows only; association is not proof "
            "of leakage or causality"
        ),
        "model_bundle_written": False,
        "feature_parquet_written": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    print("\nTest metrics at each variant's validation-selected threshold:")
    print(selected.round(4).to_string(index=False))
    print("\nTest metrics at shared period-plus-four validation threshold:")
    print(shared.round(4).to_string(index=False))
    print("\nTrain-only feature audit:")
    print(audit.round(5).to_string(index=False))
    print(f"\nReports saved to: {output_dir}")
    print("No model bundle or cached feature files were modified.")
    return selected, shared


if __name__ == "__main__":
    run_experiment()
