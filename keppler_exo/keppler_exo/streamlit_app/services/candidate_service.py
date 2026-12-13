"""Candidate discovery helpers backed only by the saved test split."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from keppler_exo.streamlit_app.utils.data_loader import AppData


CLASS_NAMES = {
    0: "PC (planet candidate)",
    1: "AFP (astrophysical false positive)",
    2: "NTP (non-transiting phenomenon)",
}


def sample_test_candidates(
    data: AppData,
    n: int = 5,
    *,
    exclude_row_ids: Iterable[int] = (),
    random_state: int | None = None,
) -> pd.DataFrame:
    """Return random TCEs from the saved test split, without replacement.

    Pass the previous selection's row_id values in exclude_row_ids to make a
    refresh return different candidates.
    """
    if n <= 0:
        raise ValueError("n must be a positive integer.")

    test_indices = np.asarray(data.split["test"], dtype=np.int64)
    excluded = {int(row_id) for row_id in exclude_row_ids}
    available = np.asarray([row_id for row_id in test_indices if row_id not in excluded])
    if len(available) < n:
        raise ValueError(
            f"Only {len(available)} unshown test candidates remain; cannot sample {n}. "
            "Clear the previous selection to start a new cycle."
        )

    rng = np.random.default_rng(random_state)
    selected = rng.choice(available, size=n, replace=False)
    candidates = data.metadata.iloc[selected].copy().reset_index(drop=True)
    candidates["binary_label"] = data.split["y"][selected]
    candidates["original_label"] = data.views["label"][selected]
    candidates["original_class"] = candidates["original_label"].map(CLASS_NAMES)
    return candidates


def get_candidate_views(data: AppData, row_id: int) -> dict[str, np.ndarray]:
    """Return one test candidate's four light-curve views after alignment checks."""
    if isinstance(row_id, bool) or not isinstance(row_id, (int, np.integer)):
        raise TypeError("row_id must be an integer.")

    test_indices = np.asarray(data.split["test"], dtype=np.int64)
    if row_id not in set(test_indices.tolist()):
        raise KeyError(f"Candidate row_id {row_id} is not part of the saved test split.")
    if row_id < 0 or row_id >= len(data.metadata):
        raise KeyError(f"Candidate row_id {row_id} is outside the available dataset.")

    metadata_row = data.metadata.iloc[row_id]
    if metadata_row["kepid"] != data.views["kepid"][row_id]:
        raise ValueError(f"KIC alignment check failed for candidate row_id {row_id}.")
    if metadata_row["tce_plnt_num"] != data.views["tce_num"][row_id]:
        raise ValueError(f"TCE alignment check failed for candidate row_id {row_id}.")

    return {
        key: data.views[key][row_id : row_id + 1].copy()
        for key in ("global_view", "local_view", "odd_view", "even_view")
    }
