"""Script to train the exoplanet classification model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from keppler_exo.training import (
    extract_features,
    get_feature_columns,
    train_model,
    tune_hyperparameters,
    find_thresholds,
    evaluate_model,
    save_model,
    TrainingConfig,
    ModelBundle,
    check_sklearn_version,
    get_feature_importance,
    scores,
)
from keppler_exo.configs import get_settings


def main():
    parser = argparse.ArgumentParser(description="Train exoplanet classifier")
    parser.add_argument("--views", type=Path, default="outputs/kepler_views.npz", help="Views NPZ")
    parser.add_argument("--split", type=Path, default="outputs/kepler_split.npz", help="Split NPZ")
    parser.add_argument("--meta", type=Path, default="outputs/kepler_meta.parquet", help="Metadata parquet")
    parser.add_argument("--features-dir", type=Path, default="outputs", help="Features directory")
    parser.add_argument("--model-output", type=Path, default="outputs/exoplanet_rf.joblib", help="Model output path")
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning")
    parser.add_argument(
        "--include-catalog-features", action="store_true",
        help="Include catalog-derived predictors (may introduce target leakage); off by default"
    )
    parser.add_argument("--threshold-mode", choices=["f1", "recall90"], default="f1", help="Threshold selection")
    args = parser.parse_args()

    check_sklearn_version()
    settings = get_settings()

    # Load data
    print("Loading data...")
    d = np.load(args.views)
    G, L, O, E, K = d["global_view"], d["local_view"], d["odd_view"], d["even_view"], d["kepid"]
    s = np.load(args.split)
    train_idx, val_idx, test_idx = s["train"], s["val"], s["test"]
    y = s["y"]
    meta = pd.read_parquet(args.meta)

    # Extract features for each split
    print("Extracting features...")
    feats = {}

    # Augmented train set
    aug_path = args.features_dir / "kepler_train_aug.npz"
    if aug_path.exists():
        a = np.load(aug_path)
        X_aug = extract_features(
            a["global_view"], a["local_view"], a["odd_view"], a["even_view"],
            meta=meta.iloc[a["source_row"]].reset_index(drop=True),
            include_catalog=args.include_catalog_features,
        )
        X_aug["label"], X_aug["kepid"] = a["y"], a["kepid"]
        feat_path = args.features_dir / "features_train_aug.parquet"
        X_aug.to_parquet(feat_path)
        feats["train_aug"] = X_aug
        print(f"  train_aug: {len(X_aug):6d} TCEs")
    else:
        print("Augmented training set not found, using original")

    for name, ix in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        X = extract_features(
            G[ix], L[ix], O[ix], E[ix],
            meta=meta.iloc[ix].reset_index(drop=True),
            include_catalog=args.include_catalog_features,
        )
        X["label"], X["kepid"] = y[ix], K[ix]
        feat_path = args.features_dir / f"features_{name}.parquet"
        X.to_parquet(feat_path)
        feats[name] = X
        print(f"  {name:9s}: {len(X):6d} TCEs")

    n_feat = feats["train"].shape[1] - 2
    print(f"\nExtracted {n_feat} features per TCE")

    # Load feature arrays
    FEATS = get_feature_columns(include_catalog=args.include_catalog_features)

    def XY(name: str):
        X = feats[name][FEATS].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        return X, feats[name]["label"].values

    X_tr, y_tr = XY("train")
    X_va, y_va = XY("val")
    X_te, y_te = XY("test")

    # Determine training data (augmented vs original)
    if "train_aug" in feats:
        X_fit, y_fit = XY("train_aug")
        class_weight = None  # Augmented data is already balanced
        trained_on = "augmented data"
    else:
        X_fit, y_fit = X_tr, y_tr
        class_weight = "balanced"
        trained_on = "original data + balanced weights"

    print(f"\nTraining on: {trained_on}")
    print(f"Train size: {len(y_fit)} | Val: {len(y_va)} | Test: {len(y_te)}")

    # Base config
    base_config = TrainingConfig(
        n_estimators=settings.n_estimators,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=settings.random_state
    )

    # Hyperparameter tuning
    if args.tune:
        print("\nRunning hyperparameter tuning...")
        best_config = tune_hyperparameters(X_fit, y_fit, X_va, y_va, base_config)
        config = best_config
    else:
        config = TrainingConfig(
            n_estimators=settings.n_estimators,
            max_depth=settings.max_depth,
            min_samples_leaf=settings.min_samples_leaf,
            max_features=settings.max_features,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=settings.random_state
        )

    # Train final model
    print("\nTraining final model...")
    model = train_model(X_fit, y_fit, config)

    # Find best threshold on validation
    print("Finding optimal threshold...")
    _, p_va = scores(model, X_va, y_va)
    thr_f1, thr_r90 = find_thresholds(p_va, y_va)

    threshold = thr_f1 if args.threshold_mode == "f1" else thr_r90
    print(f"Selected threshold ({args.threshold_mode}): {threshold:.3f}")

    # Evaluate
    results = evaluate_model(model, X_va, y_va, X_te, y_te, threshold)

    print(f"\nFINAL TEST RESULTS (threshold {threshold:.3f})")
    for k, v in results["test"].items():
        if k not in ("predictions", "probabilities"):
            print(f"  {k:10s} {v:.4f}")

    # Per-class breakdown on test
    Y3_test = np.load(args.views)["label"][test_idx]
    names = {0: "PC (planet candidate)", 1: "AFP (astrophysical false positive)", 2: "NTP (non-transiting phenomenon)"}
    print("\nPredicted 'planet' by original class:")
    pred_te = results["test"]["predictions"]
    for code, nm in names.items():
        m = Y3_test == code
        print(f"  {nm:36s}: {pred_te[m].sum():4d} / {m.sum():4d}  ({100*pred_te[m].mean():.1f}%)")

    # Feature importance
    print("\nComputing feature importance...")
    imp, grp = get_feature_importance(model, FEATS)
    print("\nTop 15 features (permutation importance):")
    # Note: permutation importance is slow, skipping for now
    print(grp.to_string())

    # Save model
    if settings.save_model:
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        bundle = ModelBundle(
            model=model,
            features=FEATS,
            threshold=float(threshold),
            params={
                "max_depth": config.max_depth,
                "min_samples_leaf": config.min_samples_leaf,
                "max_features": config.max_features,
            },
            trained_on=trained_on
        )
        save_model(bundle, args.model_output)

    print("\nDone!")


if __name__ == "__main__":
    main()