"""Controlled comparison of baseline and orbital-period feature models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from keppler_exo.configs import get_settings
from keppler_exo.scripts.train import load_cached_features, load_original_test_labels
from keppler_exo.training import TrainingConfig, find_thresholds, get_feature_columns, scores, train_model


def _xy(frame, columns):
    return frame[columns].replace([np.inf, -np.inf], np.nan).astype(np.float32), frame["label"].to_numpy()


def _metrics(name, y, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "model": name, "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "accuracy": float(accuracy_score(y, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _class_breakdown(name, labels, predictions):
    names = {0: "PC (planet candidate)", 1: "AFP (astrophysical false positive)",
             2: "NTP (non-transiting phenomenon)"}
    rows = []
    for code, label in names.items():
        mask = labels == code
        if mask.any():
            total = int(mask.sum())
            predicted = int(predictions[mask].sum())
            rows.append({"model": name, "original_class": label, "total": total,
                         "predicted_planet": predicted, "rate_percent": 100 * predicted / total})
    unknown = sorted(set(np.unique(labels).tolist()) - set(names))
    if unknown:
        raise ValueError(f"Unexpected original class codes: {unknown}")
    return rows


def compare_feature_variants(features_dir: Path, views_path: Path, split_path: Path,
                             output_dir: Path):
    """Fit both models identically; choose thresholds on validation only."""
    baseline_cols = get_feature_columns()
    period_cols = get_feature_columns(include_period_feature=True)
    frames = load_cached_features(features_dir, period_cols)
    original_labels = load_original_test_labels(views_path, split_path, frames["test"])
    settings = get_settings()
    augmented = "train_aug" in frames
    config = TrainingConfig(
        n_estimators=settings.n_estimators, max_depth=settings.max_depth,
        min_samples_leaf=settings.min_samples_leaf, max_features=settings.max_features,
        class_weight=None if augmented else "balanced", n_jobs=-1,
        random_state=settings.random_state,
    )
    results = {}
    for name, columns in (("baseline_161", baseline_cols), ("period_162", period_cols)):
        print(f"
Training {name} ({len(columns)} features)...")
        train_frame = frames["train_aug"] if augmented else frames["train"]
        X_train, y_train = _xy(train_frame, columns)
        X_val, y_val = _xy(frames["val"], columns)
        X_test, y_test = _xy(frames["test"], columns)
        model = train_model(X_train, y_train, config)
        _, val_prob = scores(model, X_val, y_val)
        threshold, _ = find_thresholds(val_prob, y_val)
        _, test_prob = scores(model, X_test, y_test)
        results[name] = {"threshold": threshold, "probabilities": test_prob}
        print(f"Validation-selected F1 threshold: {threshold:.4f}")

    y_test = frames["test"]["label"].to_numpy()
    baseline_threshold = results["baseline_161"]["threshold"]
    selected_rows, common_rows, class_rows = [], [], []
    for name, result in results.items():
        prob = result["probabilities"]
        selected_pred = (prob >= result["threshold"]).astype(int)
        selected_rows.append(_metrics(name, y_test, prob, result["threshold"]))
        common_rows.append(_metrics(name, y_test, prob, baseline_threshold))
        class_rows.extend(_class_breakdown(name, original_labels, selected_pred))

    selected = pd.DataFrame(selected_rows)
    common = pd.DataFrame(common_rows)
    classes = pd.DataFrame(class_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_dir / "metrics_validation_selected_thresholds.csv", index=False)
    common.to_csv(output_dir / "metrics_common_baseline_threshold.csv", index=False)
    classes.to_csv(output_dir / "original_class_breakdown.csv", index=False)
    protocol = {
        "threshold_selection": "Best F1 selected independently on validation data",
        "common_threshold": {"source": "baseline validation-selected threshold",
                             "value": float(baseline_threshold)},
        "test_set_used_for_final_metrics_only": True,
        "thresholds": {name: float(result["threshold"]) for name, result in results.items()},
    }
    (output_dir / "comparison_protocol.json").write_text(json.dumps(protocol, indent=2),
                                                          encoding="utf-8")
    print("\nTest metrics at validation-selected thresholds:")
    print(selected.round(4).to_string(index=False))
    print("\nTest metrics at shared baseline validation threshold:")
    print(common.round(4).to_string(index=False))
    print("\nOriginal PC/AFP/NTP breakdown:")
    print(classes.round(3).to_string(index=False))
    print(f"\nReports saved to: {output_dir}")
    return selected, common, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--views", type=Path, default=Path("outputs/kepler_views.npz"))
    parser.add_argument("--split", type=Path, default=Path("outputs/kepler_split.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/period_feature_comparison"))
    args = parser.parse_args()
    compare_feature_variants(args.features_dir, args.views, args.split, args.output_dir)


if __name__ == "__main__":
    main()
