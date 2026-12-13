"""KIC-level discovery across the complete local TCE catalogue."""

import numpy as np
import pandas as pd

from keppler_exo.streamlit_app.utils.data_loader import AppData


def filter_test_kic_ids(kic_ids: list[int], query: str) -> list[int]:
    """Filter test-set KIC IDs by the digits entered in the catalogue search."""
    search = query.strip()
    if not search:
        return list(kic_ids)
    return [kepid for kepid in kic_ids if search in str(kepid)]


def list_kic_ids(data: AppData) -> list[int]:
    """Return every unique KIC ID present in the local metadata catalogue."""
    return sorted({int(value) for value in data.metadata["kepid"].dropna().tolist()})


def get_candidates_for_kic(data: AppData, kepid: int) -> pd.DataFrame:
    """Return every local TCE for a KIC, annotated with its saved data split.

    The split annotation controls whether a candidate is eligible for the
    held-out-test prediction workflow. No split membership is changed.
    """
    if isinstance(kepid, bool) or not isinstance(kepid, (int, np.integer)):
        raise TypeError("kepid must be an integer.")

    selected = data.metadata.loc[data.metadata["kepid"] == int(kepid)].copy()
    if selected.empty:
        raise KeyError(f"KIC {kepid} is not present in the local metadata catalogue.")

    row_ids = selected["row_id"].to_numpy(dtype=np.int64)
    split_names = np.full(len(data.metadata), "unassigned", dtype=object)
    for name in ("train", "val", "test"):
        indices = np.asarray(data.split[name], dtype=np.int64)
        split_names[indices] = name

    selected["row_id"] = selected["row_id"].astype(int)
    selected["data_split"] = split_names[row_ids]
    selected["binary_label"] = np.asarray(data.split["y"])[row_ids]
    selected["original_label"] = np.asarray(data.views["label"])[row_ids]
    selected = selected.sort_values("tce_plnt_num").reset_index(drop=True)
    return selected


def list_test_kic_ids(data: AppData) -> list[int]:
    """Return sorted unique KIC IDs represented in the saved test split."""
    indices = np.asarray(data.split["test"], dtype=np.int64)
    return sorted({int(value) for value in data.metadata.iloc[indices]["kepid"].tolist()})


def get_test_candidates_for_kic(data: AppData, kepid: int) -> pd.DataFrame:
    """Return only test-set TCEs for a KIC (legacy test-only helper)."""
    candidates = get_candidates_for_kic(data, kepid)
    selected = candidates.loc[candidates["data_split"] == "test"].copy()
    if selected.empty:
        raise KeyError(f"KIC {kepid} has no TCE records in the saved test split.")
    return selected.reset_index(drop=True)
