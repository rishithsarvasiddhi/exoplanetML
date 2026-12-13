"""Tests for KIC catalogue and detail discovery services."""

import numpy as np
import pandas as pd
import pytest

from keppler_exo.streamlit_app.services.kic_service import (
    get_test_candidates_for_kic,
    list_test_kic_ids,
)
from keppler_exo.streamlit_app.utils.data_loader import AppData


def _data():
    kepids = np.array([101, 102, 101, 103, 104, 102, 105, 101])
    tce_nums = np.array([1, 1, 2, 1, 1, 2, 1, 3])
    metadata = pd.DataFrame({
        "row_id": np.arange(8),
        "kepid": kepids,
        "tce_plnt_num": tce_nums,
        "tce_period": np.arange(8, dtype=float) + 1,
        "tce_duration": np.ones(8),
        "tce_depth": np.ones(8),
        "tce_model_snr": np.ones(8),
    })
    views = {
        "global_view": np.ones((8, 2001), dtype=np.float32),
        "local_view": np.ones((8, 201), dtype=np.float32),
        "odd_view": np.ones((8, 201), dtype=np.float32),
        "even_view": np.ones((8, 201), dtype=np.float32),
        "label": np.array([0, 1, 2, 0, 1, 0, 2, 0]),
        "kepid": kepids,
        "tce_num": tce_nums,
    }
    split = {
        "train": np.array([0, 1, 2]),
        "val": np.array([3, 4]),
        "test": np.array([5, 6, 7]),
        "y": np.array([0, 1, 0, 1, 0, 1, 0, 1]),
    }
    return AppData(metadata, views, split)


def test_catalogue_lists_unique_kic_ids_from_test_split_only():
    assert list_test_kic_ids(_data()) == [101, 102, 105]


def test_kic_detail_returns_all_matching_test_tces_in_order():
    result = get_test_candidates_for_kic(_data(), 101)
    assert result["row_id"].tolist() == [7]
    assert result["tce_plnt_num"].tolist() == [3]


def test_kic_detail_returns_multiple_test_tces_for_same_kic():
    data = _data()
    # Keep all three TCEs for KIC 101 in the same split, as the grouped
    # train/validation/test split used by the project guarantees.
    data.split["train"] = np.array([1])
    data.split["val"] = np.array([3, 4, 5])
    data.split["test"] = np.array([0, 2, 6, 7])

    result = get_test_candidates_for_kic(data, 101)

    assert result["row_id"].tolist() == [0, 2, 7]
    assert result["tce_plnt_num"].tolist() == [1, 2, 3]


def test_kic_detail_rejects_unknown_or_non_test_kic():
    with pytest.raises(KeyError, match="no TCE records"):
        get_test_candidates_for_kic(_data(), 103)


def test_kic_detail_rejects_non_integer_kic():
    with pytest.raises(TypeError, match="integer"):
        get_test_candidates_for_kic(_data(), "101")
