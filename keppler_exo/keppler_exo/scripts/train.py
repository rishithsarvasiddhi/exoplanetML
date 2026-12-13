"""Script to train and evaluate the exoplanet classification model."""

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


def load_cached_features(
    features_dir: Path,
    feature_columns: list[str],
    include_augmented: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load and validate previously extracted feature parquet files."""
    names = ["train", "val", "test"]
    if include_augmented and (features_dir / "features_train_aug.parquet").exists():
        names.append("train_aug")

    frames: dict[str, pd.DataFrame] = {}
    required = set(feature_columns) | {"label"}
    for name in names:
        path = features_dir / f"features_{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"Cached features not found: {path}. Run training without "
                "--reuse-features once to generate the feature files."
            )
        frame = pd.read_parquet(path)
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {missing}. "
                "Regenerate features with the same catalog-feature setting."
            )
        labels = frame["label"].to_numpy()
        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"{path} contains labels other than binary 0/1.")
        if name in ("val", "test") and np.unique(labels).size != 2:
            raise ValueError(f"{path} must contain both classes for evaluation metrics.")
        frames[name] = frame

    expected = set(feature_columns)
    for name, frame in frames.items():
        actual = set(frame.columns) - {"label", "kepid"}
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"{features_dir / f'features_{name}.parquet'} has an incompatible "
                f"feature schema (missing={missing}, unexpected={extra}). "
                "Regenerate all cached feature files using the same options."
            )
    return frames


def load_original_test_labels(
    views_path: Path,
    split_path: Path,
    cached_test: pd.DataFrame,
) -> np.ndarray:
    """Load original three-class labels aligned to cached test predictions."""
    with np.load(views_path) as views:
        original_labels = views["label"]
        original_kepids = views["kepid"]
    with np.load(split_path) as split:
        test_indices = split["test"]

    expected_kepids = original_kepids[test_indices]
    if len(cached_test) != len(test_indices):
        raise ValueError(
            "Cached test features and original test split have different row counts."
        )
    if "kepid" not in cached_test.columns:
        raise ValueError(
            "Cached test features must contain 'kepid' to align original class labels."
        )
    if not np.array_equal(cached_test["kepid"].to_numpy(), expected_kepids):
        raise ValueError(
            "Cached test feature rows do not match the original test split order. "
            "Regenerate the cached test features before requesting the class breakdown."
        )
    return original_labels[test_indices]


def main():
    parser = argparse.ArgumentParser(description="Train exoplanet classifier")
    parser.add_argument("--views", type=Path, default="outputs/kepler_views.npz", help="Views NPZ")
    parser.add_argument("--split", type=Path, default="outputs/kepler_split.npz", help="Split NPZ")
    parser.add_argument("--meta", type=Path, default="outputs/kepler_meta.parquet", help="Metadata parquet")
    parser.add_argument("--features-dir", type=Path, default="outputs", help="Features directory")
    parser.add_argument("--model-output", type=Path, default="outputs/exoplanet_rf.joblib", help="Model output path")
    parser.add_argument("--reuse-features", action="store_true",
                        help="Train from existing features_*.parquet files; skip feature extraction")
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning")
    parser.add_argument(
        "--include-catalog-features", action="store_true",
        help="Include all catalog-derived predictors (requires provenance review)"
    )
    parser.add_argument(
        "--include-period-feature", action="store_true",
        help="Add tce_period as the only direct catalog predictor"
    )
    parser.add_argument("--threshold-mode", choices=["f1", "recall90"], default="f1", help="Threshold selection")
    args = parser.parse_args()

    check_sklearn_version()
    settings = get_settings()
    FEATS = get_feature_columns(
        include_catalog=args.include_catalog_features,
        include_period_feature=args.include_period_feature,
    )

    if args.reuse_features:
        print("Loading cached features (feature extraction skipped)...")
        feats = load_cached_features(args.features_dir, FEATS)
    else:
        print("Loading data...")
        d = np.load(args.views)
        G, L, O, E, K = d["global_view"], d["local_view"], d["odd_view"], d["even_view"], d["kepid"]
        s = np.load(args.split)
        train_idx, val_idx, test_idx = s["train"], s["val"], s["test"]
        y = s["y"]
        meta = pd.read_parquet(args.meta)

        print("Extracting features...")
        feats = {}
        aug_path = args.features_dir / "kepler_train_aug.npz"
        if aug_path.exists():
            a = np.load(aug_path)
            X_aug = extract_features(
                a["global_view"], a["local_view"], a["odd_view"], a["even_view"],
                meta=meta.iloc[a["source_row"]].reset_index(drop=True),
                include_catalog=args.include_catalog_features,
                include_period_feature=args.include_period_feature,
            )
            X_aug["label"], X_aug["kepid"] = a["y"], a["kepid"]
            X_aug.to_parquet(args.features_dir / "features_train_aug.parquet")
            feats["train_aug"] = X_aug
            print(f"  train_aug: {len(X_aug):6d} TCEs")
        else:
            print("Augmented training set not found, using original")

        for name, ix in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            X = extract_features(
                G[ix], L[ix], O[ix], E[ix],
                meta=meta.iloc[ix].reset_index(drop=True),
                include_catalog=args.include_catalog_features,
                include_period_feature=args.include_period_feature,
            )
            X["label"], X["kepid"] = y[ix], K[ix]
            X.to_parquet(args.features_dir / f"features_{name}.parquet")
            feats[name] = X
            print(f"  {name:9s}: {len(X):6d} TCEs")

    n_feat = len(FEATS)
    print(f"\nUsing {n_feat} cached/extracted features per TCE")

    def XY(name: str):
        X = feats[name][FEATS].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        return X, feats[name]["label"].to_numpy()

    X_tr, y_tr = XY("train")
    X_va, y_va = XY("val")
    X_te, y_te = XY("test")

    if "train_aug" in feats:
        X_fit, y_fit = XY("train_aug")
        class_weight = None
        trained_on = "augmented data"
    else:
        X_fit, y_fit = X_tr, y_tr
        class_weight = "balanced"
        trained_on = "original data + balanced weights"

    print(f"\nTraining on: {trained_on}")
    print(f"Train size: {len(y_fit)} | Val: {len(y_va)} | Test: {len(y_te)}")

    base_config = TrainingConfig(
        n_estimators=settings.n_estimators,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=settings.random_state
    )

    if args.tune:
        print("\nRunning hyperparameter tuning...")
        config = tune_hyperparameters(X_fit, y_fit, X_va, y_va, base_config)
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

    print("\nTraining final model...")
    model = train_model(X_fit, y_fit, config)

    print("Finding optimal threshold...")
    _, p_va = scores(model, X_va, y_va)
    thr_f1, thr_r90 = find_thresholds(p_va, y_va)
    threshold = thr_f1 if args.threshold_mode == "f1" else thr_r90
    print(f"Selected threshold ({args.threshold_mode}): {threshold:.3f}")

    results = evaluate_model(model, X_va, y_va, X_te, y_te, threshold)
    print(f"\nFINAL TEST RESULTS (threshold {threshold:.3f})")
    for key, value in results["test"].items():
        if key not in ("predictions", "probabilities"):
            print(f"  {key:10s} {value:.4f}")

    if args.reuse_features:
        original_labels = load_original_test_labels(args.views, args.split, feats["test"])
    else:
        original_labels = d["label"][test_idx]

    names = {
        0: "PC (planet candidate)",
        1: "AFP (astrophysical false positive)",
        2: "NTP (non-transiting phenomenon)",
    }
    print("\nPredicted 'planet' by original class:")
    predictions = results["test"]["predictions"]
    if len(original_labels) != len(predictions):
        raise ValueError("Original test labels do not match test predictions.")
    for code, label_name in names.items():
        mask = original_labels == code
        if mask.any():
            print(
                f"  {label_name:36s}: {predictions[mask].sum():4d} / "
                f"{mask.sum():4d}  ({100 * predictions[mask].mean():.1f}%)"
            )

    print("\nComputing feature importance...")
    _, group_importance = get_feature_importance(model, FEATS)
    print("\nFeature importance by group:")
    print(group_importance.to_string())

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
