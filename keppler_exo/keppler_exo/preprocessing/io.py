"""I/O utilities for downloading and loading Kepler data."""

import glob
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from huggingface_hub import snapshot_download, hf_hub_download


def download_dataset(
    repo_id: str = "nyu-planet-finders/kepler-raw-lightcurves",
    local_dir: str = "kepler_data",
    repo_type: str = "dataset"
) -> Path:
    """
    Download Kepler raw light curves dataset from Hugging Face.

    Args:
        repo_id: Hugging Face dataset repository ID
        local_dir: Local directory to save data
        repo_type: Repository type (dataset/model)

    Returns:
        Path to the downloaded data directory
    """
    path = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=local_dir,
    )
    return Path(path)


def find_shards(data_dir: str | Path) -> list[Path]:
    """Find all light curve parquet shards in the data directory."""
    data_path = Path(data_dir)
    shards = sorted(data_path.glob("lightcurves/*.parquet"))
    return shards


def load_shard(
    shard_path: str | Path,
    columns: Optional[list[str]] = None
) -> pd.DataFrame:
    """Load a single parquet shard."""
    return pd.read_parquet(shard_path, columns=columns)


def load_tce_catalog(
    repo_id: str = "nyu-planet-finders/kepler-raw-lightcurves",
    filename: str = "tces/dr24_tce.parquet",
    local_dir: str = "kepler_data"
) -> pd.DataFrame:
    """
    Load the TCE (Threshold Crossing Events) catalog.

    Args:
        repo_id: Hugging Face dataset repository ID
        filename: Path to TCE file within repo
        local_dir: Local cache directory

    Returns:
        DataFrame with TCE catalog
    """
    tce_file = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=local_dir
    )
    tces = pd.read_parquet(tce_file)
    # Filter out unknown training set labels
    tces = tces[tces.av_training_set != "UNK"].reset_index(drop=True)
    return tces


def group_tces_by_star(tces: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Group TCEs by kepid (star ID)."""
    return dict(tuple(tces.groupby("kepid")))