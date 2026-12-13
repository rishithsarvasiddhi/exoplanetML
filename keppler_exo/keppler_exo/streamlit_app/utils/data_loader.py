"""Load and validate the local assets used by the Streamlit application."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


VIEW_KEYS = ("global_view", "local_view", "odd_view", "even_view", "label", "kepid", "tce_num")
SPLIT_KEYS = ("train", "val", "test", "y")


@dataclass(frozen=True)
class AppData:
    """Validated in-memory data required by the interactive application."""

    metadata: pd.DataFrame
    views: dict[str, np.ndarray]
    split: dict[str, np.ndarray]


def load_app_data(
    output_dir: str | Path = "outputs",
    *,
    metadata_name: str = "kepler_meta.parquet",
    views_name: str = "kepler_views.npz",
    split_name: str = "kepler_split.npz",
) -> AppData:
    """Load local metadata, light-curve views, and split indices.

    The metadata row_id is expected to be the original row index used when
    the views and split files were created. This relationship is validated
    before any candidate can be sampled.
    """
    output_path = Path(output_dir)
    metadata_path = output_path / metadata_name
    views_path = output_path / views_name
    split_path = output_path / split_name

    for path in (metadata_path, views_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required application data file not found: {path}")

    metadata = pd.read_parquet(metadata_path)
    with np.load(views_path, allow_pickle=False) as archive:
        missing = sorted(set(VIEW_KEYS) - set(archive.files))
        if missing:
            raise ValueError(f"{views_path} is missing required arrays: {missing}")
        views = {key: archive[key].copy() for key in VIEW_KEYS}

    with np.load(split_path, allow_pickle=False) as archive:
        missing = sorted(set(SPLIT_KEYS) - set(archive.files))
        if missing:
            raise ValueError(f"{split_path} is missing required arrays: {missing}")
        split = {key: archive[key].copy() for key in SPLIT_KEYS}

    validate_app_data(metadata, views, split)
    return AppData(metadata=metadata, views=views, split=split)


def validate_app_data(
    metadata: pd.DataFrame,
    views: dict[str, np.ndarray],
    split: dict[str, np.ndarray],
) -> None:
    """Validate row alignment and split indices across the local assets."""
    required_metadata = {"row_id", "kepid", "tce_plnt_num"}
    missing_metadata = sorted(required_metadata - set(metadata.columns))
    if missing_metadata:
        raise ValueError(f"Metadata is missing required columns: {missing_metadata}")

    n_rows = len(views["kepid"])
    if len(metadata) != n_rows:
        raise ValueError(
            f"Metadata has {len(metadata)} rows but views contain {n_rows} candidates."
        )
    if not np.array_equal(metadata["row_id"].to_numpy(), np.arange(n_rows)):
        raise ValueError("Metadata row_id values must match the original view row order.")
    if not np.array_equal(metadata["kepid"].to_numpy(), views["kepid"]):
        raise ValueError("Metadata KIC IDs do not align with the light-curve views.")
    if not np.array_equal(metadata["tce_plnt_num"].to_numpy(), views["tce_num"]):
        raise ValueError("Metadata TCE numbers do not align with the light-curve views.")

    for key in ("global_view", "local_view", "odd_view", "even_view", "label", "tce_num"):
        if len(views[key]) != n_rows:
            raise ValueError(f"View array {key!r} has an inconsistent row count.")

    if len(split["y"]) != n_rows:
        raise ValueError("Split labels do not match the number of view rows.")
    if not np.isin(split["y"], [0, 1]).all():
        raise ValueError("Binary split labels must contain only 0 and 1.")

    for name in ("train", "val", "test"):
        indices = np.asarray(split[name])
        if indices.ndim != 1:
            raise ValueError(f"{name} split indices must be one-dimensional.")
        if len(indices) and (indices.min() < 0 or indices.max() >= n_rows):
            raise ValueError(f"{name} split contains an out-of-range row index.")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"{name} split contains duplicate row indices.")

    train, val, test = (set(split[name].tolist()) for name in ("train", "val", "test"))
    if train & val or train & test or val & test:
        raise ValueError("Train, validation, and test splits must not overlap.")
