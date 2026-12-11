"""Data splitting utilities for train/validation/test splits."""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold


@dataclass
class SplitData:
    """Container for split indices and labels."""
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    y: np.ndarray
    kepid: np.ndarray


def create_splits(
    y: np.ndarray,
    kepid: np.ndarray,
    n_outer_splits: int = 7,
    n_inner_splits: int = 6,
    random_state: int = 42
) -> SplitData:
    """
    Create stratified group splits ensuring no star appears in multiple splits.

    Args:
        y: Binary labels (1=planet, 0=non-planet)
        kepid: Star IDs for grouping
        n_outer_splits: Number of outer folds (1/n_outer -> test)
        n_inner_splits: Number of inner folds (1/n_inner of rest -> val)
        random_state: Random seed

    Returns:
        SplitData with train/val/test indices
    """
    idx = np.arange(len(y))

    # Outer split: 1/n_outer -> test, rest -> train+val
    outer = StratifiedGroupKFold(
        n_splits=n_outer_splits,
        shuffle=True,
        random_state=random_state
    )
    rest, test = next(outer.split(idx, y, groups=kepid))

    # Inner split: 1/n_inner of rest -> val, remaining -> train
    inner = StratifiedGroupKFold(
        n_splits=n_inner_splits,
        shuffle=True,
        random_state=random_state
    )
    tr_i, va_i = next(inner.split(rest, y[rest], groups=kepid[rest]))
    train, val = rest[tr_i], rest[va_i]

    # Verify no star appears in multiple splits
    s_tr, s_va, s_te = set(kepid[train]), set(kepid[val]), set(kepid[test])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), \
        "A star appears in more than one split!"

    assert len(train) + len(val) + len(test) == len(y)

    return SplitData(train=train, val=val, test=test, y=y, kepid=kepid)


def save_splits(split_data: SplitData, output_path: str | Path) -> None:
    """Save split indices to NPZ file."""
    np.savez_compressed(
        output_path,
        train=split_data.train,
        val=split_data.val,
        test=split_data.test,
        y=split_data.y
    )


def load_splits(split_path: str | Path) -> SplitData:
    """Load split indices from NPZ file."""
    data = np.load(split_path)
    return SplitData(
        train=data["train"],
        val=data["val"],
        test=data["test"],
        y=data["y"],
        kepid=np.array([])  # kepid not saved in split file
    )


def print_split_summary(split_data: SplitData, kepid: np.ndarray) -> pd.DataFrame:
    """Print and return summary statistics for each split."""
    summary = pd.DataFrame({
        split: {
            "TCEs": len(ix),
            "stars": len(np.unique(kepid[ix])),
            "planets": int(split_data.y[ix].sum()),
            "non_planets": int((split_data.y[ix] == 0).sum()),
            "planet_pct": round(100 * split_data.y[ix].mean(), 1),
            "share_pct": round(100 * len(ix) / len(split_data.y), 1)
        }
        for split, ix in [
            ("train", split_data.train),
            ("val", split_data.val),
            ("test", split_data.test)
        ]
    }).T
    print(summary)
    return summary