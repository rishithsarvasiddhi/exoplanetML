"""Independent grouped holdout evaluation for catalog-feature configurations.

Run from the package directory:
    python -m keppler_exo.scripts.independent_grouped_evaluation

The original test split is deliberately never loaded or evaluated. A fresh
20% KIC-group holdout is carved from the original train+validation pool.
Training uses only the resulting development training partition, with
class_weight="balanced" and no cached augmentation (the existing augmentation
artifact was generated for the old training split and cannot be reused safely).
The holdout is evaluated once after thresholds are selected on validation data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from keppler_exo.configs import get_settings
from keppler_exo.training import (
    TrainingConfig,
    extract_features,
    find_thresholds,
    get_feature_columns,
    train_model,
)

BASE_FEATURES = "light_curve_161"
PERIOD_FOUR = [
    "tce_period", "tce_duration", "tce_depth",
    "tce_model_snr", "tce_num_transits",
]
ALL_CATALOG = [
    "tce_period", "tce_duration", "tce_depth", "tce_model_snr",
    "tce_max_mult_ev", "tce_impact", "tce_prad", "tce_steff",
    "tce_slogg", "tce_sradius", "tce_num_transits",
]
VARIANTS = {
    "baseline_161": [],
    "period_plus_four_166": PERIOD_FOUR,
    "period_plus_all_ten_172": ALL_CATALOG,
}
METRICS = ("precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy")


def grouped_holdout(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return development and holdout row indices with disjoint groups."""
    indices = np.asarray(indices, dtype=int)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    development_local, holdout_local = next(
        splitter.split(indices, labels[indices], groups=groups[indices])
    )
    development = indices[development_local]
    holdout = indices[holdout_local]
    assert_group_disjoint(groups[development], groups[holdout])
    return development, holdout


def assert_group_disjoint(left: np.ndarray, right: np.ndarray) -> None:
    """Raise when any KIC group occurs in both partitions."""
    overlap = np.intersect1d(np.unique(left), np.unique(right))
    if overlap.size:
        raise ValueError(f"KIC leakage detected across partitions: {overlap[:5].tolist()}")


def metric_values(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Compute thresholded and threshold-free binary classification metrics."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def grouped_bootstrap_intervals(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    groups: np.ndarray,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Percentile CIs from resampling KIC groups, retaining all rows per group."""
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two distinct KIC groups are required for bootstrap.")
    rows_by_group = {
        group: np.flatnonzero(groups == group) for group in unique_groups
    }
    rng = np.random.default_rng(random_state)
    samples: dict[str, list[float]] = {name: [] for name in METRICS}
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_rows = np.concatenate([rows_by_group[group] for group in sampled_groups])
        y_sample = y_true[sampled_rows]
        p_sample = probabilities[sampled_rows]
        if np.unique(y_sample).size != 2:
            continue
        values = metric_values(y_sample, p_sample, threshold)
        for name in METRICS:
            samples[name].append(float(values[name]))
    output = []
    for name, values in samples.items():
        if not values:
            lower = upper = float("nan")
        else:
            lower, upper = np.percentile(values, [2.5, 97.5])
        output.append({
            "metric": name,
            "ci_95_lower": float(lower),
            "ci_95_upper": float(upper),
            "valid_bootstrap_samples": len(values),
        })
    return pd.DataFrame(output)



def paired_grouped_bootstrap_differences(
    y_true: np.ndarray,
    probabilities_by_model: dict[str, np.ndarray],
    thresholds_by_model: dict[str, float],
    groups: np.ndarray,
    pairs: tuple[tuple[str, str], ...] = (
        ("period_plus_all_ten_172", "baseline_161"),
        ("period_plus_all_ten_172", "period_plus_four_166"),
        ("period_plus_four_166", "baseline_161"),
    ),
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Paired percentile CIs for metric differences using identical KIC resamples.

    Each replicate samples KICs once, then evaluates every model on those same
    sampled rows. Differences are first_model minus second_model. Validation-
    selected thresholds are held fixed; the holdout is never used for tuning.
    """
    y_true = np.asarray(y_true)
    groups = np.asarray(groups)
    if len(y_true) != len(groups):
        raise ValueError("y_true and groups must have the same number of rows.")
    if not probabilities_by_model:
        raise ValueError("At least one model's holdout probabilities are required.")
    for name, probabilities in probabilities_by_model.items():
        if len(probabilities) != len(y_true):
            raise ValueError(f"Probability length mismatch for model {name}.")
        if name not in thresholds_by_model:
            raise ValueError(f"Missing threshold for model {name}.")
    for first, second in pairs:
        if first not in probabilities_by_model or second not in probabilities_by_model:
            raise ValueError(f"Unknown model in paired comparison: {first}, {second}")

    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two distinct KIC groups are required for bootstrap.")
    rows_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(random_state)
    samples = {
        (first, second, metric): []
        for first, second in pairs for metric in METRICS
    }

    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_rows = np.concatenate([rows_by_group[group] for group in sampled_groups])
        y_sample = y_true[sampled_rows]
        if np.unique(y_sample).size != 2:
            continue
        model_metrics = {
            name: metric_values(
                y_sample, np.asarray(probabilities)[sampled_rows], thresholds_by_model[name]
            )
            for name, probabilities in probabilities_by_model.items()
        }
        for first, second in pairs:
            for metric in METRICS:
                samples[(first, second, metric)].append(
                    float(model_metrics[first][metric] - model_metrics[second][metric])
                )

    rows = []
    for first, second in pairs:
        for metric in METRICS:
            values = samples[(first, second, metric)]
            lower, upper = (
                np.percentile(values, [2.5, 97.5])
                if values else (float("nan"), float("nan"))
            )
            point_first = metric_values(
                y_true, np.asarray(probabilities_by_model[first]), thresholds_by_model[first]
            )[metric]
            point_second = metric_values(
                y_true, np.asarray(probabilities_by_model[second]), thresholds_by_model[second]
            )[metric]
            rows.append({
                "comparison": f"{first} minus {second}",
                "first_model": first,
                "second_model": second,
                "metric": metric,
                "holdout_difference": float(point_first - point_second),
                "ci_95_lower": float(lower),
                "ci_95_upper": float(upper),
                "bootstrap_probability_difference_gt_zero": (
                    float(np.mean(np.asarray(values) > 0)) if values else float("nan")
                ),
                "valid_bootstrap_samples": len(values),
            })
    return pd.DataFrame(rows)


def _extract_partition(
    views: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    indices: np.ndarray,
) -> pd.DataFrame:
    """Extract all optional catalog predictors for one partition only."""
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
    frame["original_label"] = views["original_labels"][indices]
    return frame


def run_evaluation(
    output_dir: Path = Path("outputs/independent_grouped_evaluation"),
    views_path: Path = Path("outputs/kepler_views.npz"),
    split_path: Path = Path("outputs/kepler_split.npz"),
    metadata_path: Path = Path("outputs/kepler_meta.parquet"),
    bootstrap_samples: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train three configurations and evaluate once on a fresh KIC holdout."""
    with np.load(views_path) as source:
        views = {key: source[key] for key in (
            "global_view", "local_view", "odd_view", "even_view", "kepid", "label"
        )}
    with np.load(split_path) as source:
        old_train = source["train"]
        old_val = source["val"]
        old_test = source["test"]
        split_labels = source["y"]

    if len(old_test) == 0 or len(old_train) + len(old_val) + len(old_test) != len(split_labels):
        raise ValueError("Existing split file is incomplete or inconsistent.")
    if not np.array_equal(split_labels, (views["label"] == 0).astype(int)):
        raise ValueError("Split labels do not align with the views archive.")

    # Explicitly exclude the previously inspected test set from every operation.
    development_pool = np.concatenate([old_train, old_val])
    views["binary_labels"] = split_labels
    views["original_labels"] = views["label"]
    metadata = pd.read_parquet(metadata_path)
    if len(metadata) != len(split_labels):
        raise ValueError("Metadata row count does not match the views/split arrays.")

    settings = get_settings()
    development_indices, holdout_indices = grouped_holdout(
        development_pool, split_labels, views["kepid"],
        n_splits=5, random_state=settings.random_state,
    )
    train_indices, val_indices = grouped_holdout(
        development_indices, split_labels, views["kepid"],
        n_splits=5, random_state=settings.random_state + 1,
    )
    assert_group_disjoint(views["kepid"][train_indices], views["kepid"][val_indices])
    assert_group_disjoint(views["kepid"][train_indices], views["kepid"][holdout_indices])
    assert_group_disjoint(views["kepid"][val_indices], views["kepid"][holdout_indices])
    assert_group_disjoint(views["kepid"][old_test], views["kepid"][holdout_indices])

    print(
        f"Fresh split: train={len(train_indices)} TCEs/"
        f"{len(np.unique(views['kepid'][train_indices]))} KICs, "
        f"validation={len(val_indices)} TCEs/"
        f"{len(np.unique(views['kepid'][val_indices]))} KICs, "
        f"holdout={len(holdout_indices)} TCEs/"
        f"{len(np.unique(views['kepid'][holdout_indices]))} KICs"
    )
    print("Previously inspected original test split is excluded.")

    train_frame = _extract_partition(views, metadata, train_indices)
    val_frame = _extract_partition(views, metadata, val_indices)
    holdout_frame = _extract_partition(views, metadata, holdout_indices)

    settings = get_settings()
    config = TrainingConfig(
        n_estimators=settings.n_estimators,
        max_depth=settings.max_depth,
        min_samples_leaf=settings.min_samples_leaf,
        max_features=settings.max_features,
        class_weight="balanced",
        n_jobs=-1,
        random_state=settings.random_state,
    )

    results: list[dict[str, Any]] = []
    intervals: list[pd.DataFrame] = []
    class_rows: list[dict[str, Any]] = []
    holdout_probabilities: dict[str, np.ndarray] = {}
    selected_thresholds: dict[str, float] = {}
    base_columns = get_feature_columns()
    for name, catalog_columns in VARIANTS.items():
        columns = base_columns + catalog_columns
        X_train = train_frame[columns].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        X_val = val_frame[columns].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        X_holdout = holdout_frame[columns].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        y_train = train_frame["label"].to_numpy()
        y_val = val_frame["label"].to_numpy()
        y_holdout = holdout_frame["label"].to_numpy()

        print(f"Training {name} ({len(columns)} features), without old augmentation...")
        model = train_model(X_train, y_train, config)
        validation_probability = model.predict_proba(X_val)[:, 1]
        threshold, _ = find_thresholds(validation_probability, y_val)

        # This is the only point at which fresh-holdout predictions are produced.
        holdout_probability = model.predict_proba(X_holdout)[:, 1]
        holdout_probabilities[name] = holdout_probability.copy()
        selected_thresholds[name] = float(threshold)
        metric_row = {"model": name, "features": len(columns)}
        metric_row.update(metric_values(y_holdout, holdout_probability, threshold))
        results.append(metric_row)

        ci = grouped_bootstrap_intervals(
            y_holdout, holdout_probability, threshold,
            holdout_frame["kepid"].to_numpy(),
            n_bootstrap=bootstrap_samples,
            random_state=settings.random_state,
        )
        ci.insert(0, "model", name)
        intervals.append(ci)

        prediction = (holdout_probability >= threshold).astype(int)
        for code, class_name in {0: "PC", 1: "AFP", 2: "NTP"}.items():
            mask = holdout_frame["original_label"].to_numpy() == code
            if mask.any():
                class_rows.append({
                    "model": name,
                    "original_class": class_name,
                    "total_tces": int(mask.sum()),
                    "predicted_planet": int(prediction[mask].sum()),
                    "predicted_planet_rate": float(prediction[mask].mean()),
                    "distinct_kics": int(holdout_frame.loc[mask, "kepid"].nunique()),
                })
        print(f"  validation-selected threshold: {threshold:.4f}")

    metrics = pd.DataFrame(results)
    confidence = pd.concat(intervals, ignore_index=True)
    class_breakdown = pd.DataFrame(class_rows)
    paired_differences = paired_grouped_bootstrap_differences(
        y_holdout,
        holdout_probabilities,
        selected_thresholds,
        holdout_frame["kepid"].to_numpy(),
        n_bootstrap=bootstrap_samples,
        random_state=settings.random_state,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "holdout_metrics.csv", index=False)
    confidence.to_csv(output_dir / "kic_bootstrap_confidence_intervals.csv", index=False)
    class_breakdown.to_csv(output_dir / "original_class_breakdown.csv", index=False)
    paired_differences.to_csv(output_dir / "paired_model_differences.csv", index=False)

    split_manifest = {
        "seed": settings.random_state,
        "old_test_indices_used": False,
        "old_test_kics_overlap_with_fresh_holdout": 0,
        "development_pool": "original train + validation rows only",
        "historical_exposure_caveat": (
            "These KICs were not in the old test split, but some were part of the old "
            "training pool used in prior experiments. This is a fresh out-of-sample "
            "evaluation for the new fit, not a completely untouched external dataset."
        ),
        "fresh_holdout_fraction": "one fold of StratifiedGroupKFold(n_splits=5), approximately 20%",
        "validation_fraction_of_development": "one fold of StratifiedGroupKFold(n_splits=5), approximately 20%",
        "grouping": "kepid; all TCEs for a KIC remain in one partition",
        "counts": {
            "old_test_tces_excluded": int(len(old_test)),
            "train_tces": int(len(train_indices)),
            "validation_tces": int(len(val_indices)),
            "fresh_holdout_tces": int(len(holdout_indices)),
            "train_kics": int(np.unique(views["kepid"][train_indices]).size),
            "validation_kics": int(np.unique(views["kepid"][val_indices]).size),
            "fresh_holdout_kics": int(np.unique(views["kepid"][holdout_indices]).size),
        },
        "variants": VARIANTS,
        "training": "same Random Forest settings and seed; original rows only; class_weight=balanced",
        "augmentation": "disabled; prior augmentation artifact belongs to the old train split",
        "threshold_selection": "F1 threshold selected using validation predictions only",
        "holdout_use": "one final evaluation per model; no tuning or feature selection",
        "uncertainty": f"{bootstrap_samples} KIC-cluster bootstrap replicates; percentile 95% intervals",
        "paired_comparisons": "Same KIC resample is used for every model in each replicate; differences are first model minus second; validation-selected thresholds remain fixed.",
        "artifacts": "reports only; no model bundle or cached feature files written",
        "caveat": (
            "The shared engineered feature extractor computes secondary-eclipse features "
            "using catalog period and duration even in the nominal 161-feature baseline. "
            "Thus baseline_161 is the established 161-column feature set, not a strictly "
            "catalog-independent model."
        ),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    print("\nFresh grouped-holdout metrics (one evaluation):")
    print(metrics.round(4).to_string(index=False))
    print("\nKIC-cluster bootstrap 95% intervals:")
    print(confidence.round(4).to_string(index=False))
    print("\nPaired KIC-bootstrap model differences (first minus second):")
    print(paired_differences.round(4).to_string(index=False))
    print("\nOriginal PC/AFP/NTP breakdown:")
    print(class_breakdown.round(4).to_string(index=False))
    print(f"\nReports saved to: {output_dir}")
    print("No model bundle, cached feature files, or original split files were modified.")
    return metrics, confidence, paired_differences


if __name__ == "__main__":
    run_evaluation()
