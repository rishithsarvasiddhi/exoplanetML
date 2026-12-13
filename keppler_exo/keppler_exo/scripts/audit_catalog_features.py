"""Audit catalog predictors before using them in model training.

This is a screening report, not proof that a feature is leakage-free. It uses
only the original training split and never fits or saves a predictive model.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer

from keppler_exo.training.features import CATALOG_FEATURES


# Preliminary review prompts. These are not automated leakage verdicts.
FEATURE_REVIEW = {
    "tce_period": ("Lower", "Measured orbital-period estimate; verify it is available at inference."),
    "tce_duration": ("Lower", "Measured/derived transit duration; verify it is not target-derived."),
    "tce_depth": ("Lower", "Transit depth from the observed signal; verify catalog provenance."),
    "tce_model_snr": ("Medium", "Detection statistic; check whether its computation or cuts encode disposition."),
    "tce_max_mult_ev": ("Medium", "Detection statistic; check catalog-generation and disposition workflow."),
    "tce_impact": ("Medium", "Fitted transit parameter; confirm it is produced independently of disposition."),
    "tce_prad": ("High", "Derived planet-radius estimate; may depend on disposition or candidate validation."),
    "tce_steff": ("Lower", "Stellar parameter; confirm source and availability at inference."),
    "tce_slogg": ("Lower", "Stellar parameter; confirm source and availability at inference."),
    "tce_sradius": ("Medium", "Stellar radius estimate; check whether its provenance depends on candidate disposition."),
    "tce_num_transits": ("Lower", "Observed transit count; confirm the same value is available at inference."),
}


def build_catalog_audit(
    metadata: pd.DataFrame,
    original_labels: np.ndarray,
    train_indices: np.ndarray,
) -> pd.DataFrame:
    """Summarize catalog feature quality and association using training rows only."""
    labels = np.asarray(original_labels)
    indices = np.asarray(train_indices)
    if labels.ndim != 1 or indices.ndim != 1:
        raise ValueError("Labels and train indices must be one-dimensional.")
    if len(metadata) != len(labels):
        raise ValueError("Metadata and original labels must have equal row counts.")
    if len(indices) == 0 or np.any(indices < 0) or np.any(indices >= len(labels)):
        raise ValueError("Train indices are empty or outside the dataset.")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Train indices must be unique.")
    missing_columns = [name for name in CATALOG_FEATURES if name not in metadata.columns]
    if missing_columns:
        raise ValueError(f"Metadata is missing catalog features: {missing_columns}")

    train = metadata.iloc[indices].reset_index(drop=True)
    y = labels[indices]
    rows = []
    for name in CATALOG_FEATURES:
        raw = pd.to_numeric(train[name], errors="coerce")
        finite = raw.replace([np.inf, -np.inf], np.nan)
        valid = finite.notna()
        unique_count = int(finite.nunique(dropna=True))
        mi = np.nan
        if valid.any() and finite[valid].nunique() > 1 and np.unique(y).size > 1:
            values = SimpleImputer(strategy="median").fit_transform(
                finite.to_numpy().reshape(-1, 1)
            )
            mi = float(mutual_info_classif(values, y, random_state=42)[0])

        class_medians = {
            f"class_{int(code)}_median": (
                float(finite[y == code].median()) if np.any(y == code) else np.nan
            )
            for code in np.unique(y)
        }
        risk, review = FEATURE_REVIEW[name]
        rows.append({
            "feature": name,
            "dtype": str(train[name].dtype),
            "missing_count": int((~valid).sum()),
            "missing_percent": float((~valid).mean() * 100),
            "unique_values": unique_count,
            "mutual_information_train": mi,
            "preliminary_review_level": risk,
            "review_question": review,
            **class_medians,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit catalog features using only the original training split."
    )
    parser.add_argument("--meta", type=Path, default=Path("outputs/kepler_meta.parquet"))
    parser.add_argument("--views", type=Path, default=Path("outputs/kepler_views.npz"))
    parser.add_argument("--split", type=Path, default=Path("outputs/kepler_split.npz"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/catalog_feature_audit")
    )
    args = parser.parse_args()

    metadata = pd.read_parquet(args.meta)
    with np.load(args.views, allow_pickle=False) as views:
        labels = views["label"]
        kepids = views["kepid"]
    with np.load(args.split, allow_pickle=False) as split:
        train_indices = split["train"]

    if "row_id" not in metadata or not np.array_equal(
        metadata["row_id"].to_numpy(), np.arange(len(metadata))
    ):
        raise ValueError("Metadata row_id must match the original dataset row order.")
    if len(metadata) != len(labels) or not np.array_equal(
        metadata["kepid"].to_numpy(), kepids
    ):
        raise ValueError("Metadata rows/KIC IDs do not align with the views dataset.")

    report = build_catalog_audit(metadata, labels, train_indices)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "catalog_feature_audit.csv"
    report.to_csv(csv_path, index=False)

    print("Catalog feature audit (original training split only)")
    print(report[[
        "feature", "missing_percent", "unique_values",
        "mutual_information_train", "preliminary_review_level",
    ]].to_string(index=False))
    print(f"\nSaved report: {csv_path}")
    print(
        "\nImportant: mutual information measures association, not leakage. "
        "Review each feature's upstream provenance and inference-time availability "
        "before approving it for model training."
    )


if __name__ == "__main__":
    main()
