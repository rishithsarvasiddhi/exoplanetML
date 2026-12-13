"""KIC-level discovery over TCEs in the saved test split."""

import numpy as np
import pandas as pd

from keppler_exo.streamlit_app.utils.data_loader import AppData


def list_test_kic_ids(data: AppData) -> list[int]:
    """Return sorted unique KIC IDs represented in the saved test split."""
    indices = np.asarray(data.split["test"], dtype=np.int64)
    return sorted({int(value) for value in data.metadata.iloc[indices]["kepid"].tolist()})


def get_test_candidates_for_kic(data: AppData, kepid: int) -> pd.DataFrame:
    """Return every TCE for a KIC that belongs to the saved test split."""
    if isinstance(kepid, bool) or not isinstance(kepid, (int, np.integer)):
        raise TypeError("kepid must be an integer.")

    indices = np.asarray(data.split["test"], dtype=np.int64)
    candidates = data.metadata.iloc[indices]
    selected = candidates.loc[candidates["kepid"] == int(kepid)].copy()
    if selected.empty:
        raise KeyError(f"KIC {kepid} has no TCE records in the saved test split.")

    selected = selected.sort_values("tce_plnt_num").reset_index(drop=True)
    selected["row_id"] = selected["row_id"].astype(int)
    selected["binary_label"] = data.split["y"][selected["row_id"].to_numpy()]
    selected["original_label"] = data.views["label"][selected["row_id"].to_numpy()]
    return selected
