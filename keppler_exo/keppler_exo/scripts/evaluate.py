"""Script to generate evaluation visualizations: confusion matrix, classification report, ROC/PR curves."""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from keppler_exo.configs import get_settings
from keppler_exo.training import get_feature_columns, scores, load_model
from keppler_exo.scripts.train import load_cached_features


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation visualizations")
    parser.add_argument("--model", type=Path, default="outputs/exoplanet_rf.joblib", help="Model path")
    parser.add_argument("--features-dir", type=Path, default="outputs", help="Features directory")
    parser.add_argument("--views", type=Path, default="outputs/kepler_views.npz", help="Views NPZ")
    parser.add_argument("--split", type=Path, default="outputs/kepler_split.npz", help="Split NPZ")
    parser.add_argument("--meta", type=Path, default="outputs/kepler_meta.parquet", help="Metadata parquet")
    parser.add_argument("--reuse-features", action="store_true", help="Use cached features")
    parser.add_argument("--include-catalog-features", action="store_true", help="Include catalog features")
    parser.add_argument("--threshold-mode", choices=["f1", "recall90"], default="f1", help="Threshold mode")
    parser.add_argument("--output-dir", type=Path, default="outputs/evaluation", help="Output directory for plots")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    FEATS = get_feature_columns(include_catalog=args.include_catalog_features)

    # Load model
    print("Loading model...")
    bundle = load_model(args.model)
    model = bundle.model
    threshold = bundle.threshold
    print(f"Model loaded (trained on: {bundle.trained_on})")
    print(f"Using threshold: {threshold:.3f}")

    # Load features
    if args.reuse_features:
        print("Loading cached features...")
        feats = load_cached_features(args.features_dir, FEATS)
    else:
        # Fall back to extracting features
        from keppler_exo.training import extract_features
        print("Loading data...")
        d = np.load(args.views)
        G, L, O, E, K = d["global_view"], d["local_view"], d["odd_view"], d["even_view"], d["kepid"]
        s = np.load(args.split)
        train_idx, val_idx, test_idx = s["train"], s["val"], s["test"]
        y = s["y"]
        meta = pd.read_parquet(args.meta)

        print("Extracting features...")
        feats = {}
        for name, ix in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            X = extract_features(
                G[ix], L[ix], O[ix], E[ix],
                meta=meta.iloc[ix].reset_index(drop=True),
                include_catalog=args.include_catalog_features,
            )
            X["label"], X["kepid"] = y[ix], K[ix]
            feats[name] = X

    # Prepare test data
    X_test = feats["test"][FEATS].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    y_test = feats["test"]["label"].to_numpy()

    # Get predictions
    print("Computing predictions...")
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    # Original class labels
    names = {
        0: "PC (planet candidate)",
        1: "AFP (astrophysical false positive)",
        2: "NTP (non-transiting phenomenon)",
    }

    # Load original labels if available
    original_labels = None
    try:
        from keppler_exo.scripts.train import load_original_test_labels
        original_labels = load_original_test_labels(args.views, args.split, feats["test"])
    except Exception as e:
        print(f"Could not load original labels: {e}")

    # ========== 1. Confusion Matrix ==========
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-Planet (0)", "Planet (1)"],
                yticklabels=["Non-Planet (0)", "Planet (1)"])
    plt.title(f"Confusion Matrix (threshold={threshold:.3f})")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(args.output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # Confusion matrix percentages
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=["Non-Planet (0)", "Planet (1)"],
                yticklabels=["Non-Planet (0)", "Planet (1)"])
    plt.title(f"Confusion Matrix % (threshold={threshold:.3f})")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(args.output_dir / "confusion_matrix_pct.png", dpi=150)
    plt.close()

    # ========== 2. Classification Report ==========
    print("Generating classification report...")
    report = classification_report(y_test, preds, target_names=["Non-Planet (0)", "Planet (1)"], output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(args.output_dir / "classification_report.csv")

    # Print to console
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Non-Planet (0)", "Planet (1)"]))

    # Also save as text
    with open(args.output_dir / "classification_report.txt", "w") as f:
        f.write(classification_report(y_test, preds, target_names=["Non-Planet (0)", "Planet (1)"]))

    # ========== 3. ROC Curve ==========
    print("Generating ROC curve...")
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Random classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_dir / "roc_curve.png", dpi=150)
    plt.close()

    # ========== 4. Precision-Recall Curve ==========
    print("Generating Precision-Recall curve...")
    precision, recall, _ = precision_recall_curve(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)

    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, color="blue", lw=2, label=f"PR curve (AUC = {pr_auc:.3f})")
    plt.axhline(y=y_test.mean(), color="navy", lw=1, linestyle="--",
                label=f"Random classifier (AP = {y_test.mean():.3f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_dir / "pr_curve.png", dpi=150)
    plt.close()

    # ========== 5. Prediction Distribution ==========
    print("Generating prediction distribution...")
    plt.figure(figsize=(8, 5))
    plt.hist(probs[y_test == 0], bins=50, alpha=0.5, label="Non-Planet (0)", density=True, color="red")
    plt.hist(probs[y_test == 1], bins=50, alpha=0.5, label="Planet (1)", density=True, color="blue")
    plt.axvline(threshold, color="black", linestyle="--", lw=2, label=f"Threshold ({threshold:.3f})")
    plt.xlabel("Predicted Probability (Planet)")
    plt.ylabel("Density")
    plt.title("Prediction Probability Distribution by True Class")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_dir / "prediction_distribution.png", dpi=150)
    plt.close()

    # ========== 6. Original Class Breakdown ==========
    if original_labels is not None:
        print("Generating original class breakdown...")
        pred_planet = preds == 1

        class_names = [names.get(i, f"Class {i}") for i in sorted(np.unique(original_labels))]
        class_counts = {name: (original_labels == i).sum() for i, name in enumerate(class_names)}
        class_planet = {name: pred_planet[original_labels == i].sum() for i, name in enumerate(class_names)}
        class_rates = {name: 100 * class_planet[name] / class_counts[name] if class_counts[name] > 0 else 0
                       for name in class_names}

        plt.figure(figsize=(8, 5))
        bars = plt.bar(class_names, [class_rates[n] for n in class_names],
                       color=["green", "orange", "red"], alpha=0.7, edgecolor="black")
        plt.axhline(y=50, color="gray", linestyle="--", alpha=0.5)
        plt.ylabel("Predicted as Planet (%)")
        plt.title("Predicted 'Planet' Rate by Original 3-Class Label")
        for bar, name in zip(bars, class_names):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                    f"{class_planet[name]}/{class_counts[name]}", ha="center", va="bottom")
        plt.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(args.output_dir / "original_class_breakdown.png", dpi=150)
        plt.close()

    # ========== 7. Save summary metrics ==========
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
    pd.Series(metrics).to_csv(args.output_dir / "summary_metrics.csv")

    print("\n=== Summary ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nAll outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()