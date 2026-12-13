"""Generate test-set reports and visualizations for a saved model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from keppler_exo.scripts.train import load_cached_features, load_original_test_labels
from keppler_exo.training import extract_features, get_feature_columns, load_model


CLASS_NAMES = {
    0: "PC (planet candidate)",
    1: "AFP (astrophysical false positive)",
    2: "NTP (non-transiting phenomenon)",
}


def validate_model_features(model_features: list[str], available_features: list[str]) -> None:
    """Ensure evaluation data has exactly the features expected by the saved model."""
    expected, available = set(model_features), set(available_features)
    missing = sorted(expected - available)
    unexpected = sorted(available - expected)
    if missing or unexpected:
        raise ValueError(
            "Evaluation feature schema does not match the saved model "
            f"(missing={missing}, unexpected={unexpected})."
        )


def predict_test_probabilities(bundle, X_test: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities from the model in a saved bundle."""
    return bundle.model.predict_proba(X_test)[:, 1]


def build_class_breakdown(
    original_labels: np.ndarray, predictions: np.ndarray
) -> list[dict[str, int | float | str]]:
    """Summarize planet predictions for each actual original label code."""
    labels = np.asarray(original_labels)
    preds = np.asarray(predictions)
    if labels.ndim != 1 or preds.ndim != 1 or len(labels) != len(preds):
        raise ValueError("Original labels and predictions must be 1-D arrays of equal length.")

    rows = []
    for code, name in CLASS_NAMES.items():
        mask = labels == code
        count = int(mask.sum())
        if count:
            predicted_planets = int(preds[mask].sum())
            rows.append({
                "code": code,
                "class": name,
                "count": count,
                "predicted_planet": predicted_planets,
                "rate_percent": 100.0 * predicted_planets / count,
            })
    unknown = sorted(set(np.unique(labels).tolist()) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unexpected original class codes: {unknown}")
    return rows


def _save_confusion_matrices(y_true, predictions, output_dir: Path, threshold: float) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    for filename, matrix, fmt, title in (
        ("confusion_matrix.png", cm, "d", "Confusion Matrix"),
        (
            "confusion_matrix_pct.png",
            cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100,
            ".1f",
            "Confusion Matrix (%)",
        ),
    ):
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            matrix, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=["Non-Planet (0)", "Planet (1)"],
            yticklabels=["Non-Planet (0)", "Planet (1)"],
        )
        plt.title(f"{title} (threshold={threshold:.3f})")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation visualizations")
    parser.add_argument("--model", type=Path, default=Path("outputs/exoplanet_rf.joblib"))
    parser.add_argument("--features-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--views", type=Path, default=Path("outputs/kepler_views.npz"))
    parser.add_argument("--split", type=Path, default=Path("outputs/kepler_split.npz"))
    parser.add_argument("--meta", type=Path, default=Path("outputs/kepler_meta.parquet"))
    parser.add_argument("--reuse-features", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    args = parser.parse_args()

    # Plotting libraries are optional; import them only when evaluation runs,
    # so the pure helper functions remain importable in minimal test installs.
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading model...")
    bundle = load_model(args.model)
    if not bundle.features:
        raise ValueError("The saved model bundle does not contain its training feature list.")
    model_features = list(bundle.features)
    threshold = float(bundle.threshold)
    print(f"Model loaded (trained on: {bundle.trained_on})")
    print(f"Using threshold: {threshold:.3f}")

    catalog_columns = (
        set(get_feature_columns(include_catalog=True))
        - set(get_feature_columns(include_catalog=False))
        - {"tce_period"}
    )
    include_catalog = bool(set(model_features) & catalog_columns)
    include_period_feature = "tce_period" in model_features and not include_catalog

    if args.reuse_features:
        print("Loading cached features...")
        feats = load_cached_features(args.features_dir, model_features)
        test_frame = feats["test"]
        original_labels = load_original_test_labels(args.views, args.split, test_frame)
    else:
        print("Loading data and extracting features...")
        with np.load(args.views) as views, np.load(args.split) as split:
            global_view = views["global_view"]
            local_view = views["local_view"]
            odd_view = views["odd_view"]
            even_view = views["even_view"]
            kepid = views["kepid"]
            original_all_labels = views["label"]
            test_indices = split["test"]
            binary_labels = split["y"]
        meta = pd.read_parquet(args.meta)
        test_frame = extract_features(
            global_view[test_indices],
            local_view[test_indices],
            odd_view[test_indices],
            even_view[test_indices],
            meta=meta.iloc[test_indices].reset_index(drop=True),
            include_catalog=include_catalog,
            include_period_feature=include_period_feature,
        )
        test_frame["label"] = binary_labels[test_indices]
        test_frame["kepid"] = kepid[test_indices]
        original_labels = original_all_labels[test_indices]

    available_features = [c for c in test_frame.columns if c not in {"label", "kepid"}]
    validate_model_features(model_features, available_features)
    X_test = (
        test_frame[model_features]
        .replace([np.inf, -np.inf], np.nan)
        .astype(np.float32)
    )
    y_test = test_frame["label"].to_numpy()
    if not np.isin(y_test, [0, 1]).all() or np.unique(y_test).size != 2:
        raise ValueError("Test labels must contain both binary classes 0 and 1.")

    print("Computing predictions...")
    probabilities = predict_test_probabilities(bundle, X_test)
    predictions = (probabilities >= threshold).astype(int)

    print("Generating confusion matrices...")
    _save_confusion_matrices(y_test, predictions, args.output_dir, threshold)

    print("Generating classification report...")
    report_text = classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["Non-Planet (0)", "Planet (1)"], zero_division=0,
    )
    report = classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["Non-Planet (0)", "Planet (1)"],
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(args.output_dir / "classification_report.csv")
    (args.output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)

    print("Generating ROC and precision-recall curves...")
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_dir / "roc_curve.png", dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, lw=2, label=f"PR curve (AP = {pr_auc:.3f})")
    plt.axhline(y_test.mean(), linestyle="--", label=f"Baseline (AP = {y_test.mean():.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_dir / "pr_curve.png", dpi=150)
    plt.close()

    print("Generating prediction distribution...")
    plt.figure(figsize=(8, 5))
    for label, name in ((0, "Non-Planet (0)"), (1, "Planet (1)")):
        plt.hist(
            probabilities[y_test == label], bins=50, alpha=0.5,
            label=name, density=True,
        )
    plt.axvline(threshold, linestyle="--", lw=2, label=f"Threshold ({threshold:.3f})")
    plt.xlabel("Predicted Probability (Planet)")
    plt.ylabel("Density")
    plt.title("Prediction Probability Distribution by True Class")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_dir / "prediction_distribution.png", dpi=150)
    plt.close()

    print("Generating original class breakdown...")
    breakdown = build_class_breakdown(original_labels, predictions)
    breakdown_df = pd.DataFrame(breakdown)
    breakdown_df.to_csv(args.output_dir / "original_class_breakdown.csv", index=False)
    plt.figure(figsize=(9, 5))
    bars = plt.bar(
        breakdown_df["class"], breakdown_df["rate_percent"],
        alpha=0.75, edgecolor="black",
    )
    plt.ylabel("Predicted as Planet (%)")
    plt.title("Predicted Planet Rate by Original 3-Class Label")
    plt.xticks(rotation=15, ha="right")
    for bar, row in zip(bars, breakdown):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f'{row["predicted_planet"]}/{row["count"]}',
            ha="center", va="bottom",
        )
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(args.output_dir / "original_class_breakdown.png", dpi=150)
    plt.close()

    metrics = {
        "threshold": threshold,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": report["Planet (1)"]["precision"],
        "recall": report["Planet (1)"]["recall"],
        "f1": report["Planet (1)"]["f1-score"],
        "support": int(report["Planet (1)"]["support"]),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    pd.Series(metrics, name="value").to_csv(args.output_dir / "summary_metrics.csv")
    print("\n=== Summary ===")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    print("\nOriginal class breakdown:")
    for row in breakdown:
        print(
            f'  {row["class"]}: {row["predicted_planet"]} / {row["count"]} '
            f'({row["rate_percent"]:.1f}%)'
        )
    print(f"\nAll outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
