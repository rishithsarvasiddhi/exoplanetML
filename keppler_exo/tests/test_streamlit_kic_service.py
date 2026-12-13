"""Tests for KIC catalogue and detail discovery services."""

import numpy as np
import pandas as pd
import pytest

from keppler_exo.streamlit_app.services.kic_service import (
    get_candidates_for_kic,
    get_test_candidates_for_kic,
    list_kic_ids,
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


def test_catalogue_lists_all_unique_kic_ids_from_metadata():
    assert list_kic_ids(_data()) == [101, 102, 103, 104, 105]


def test_test_catalogue_helper_remains_test_split_only():
    assert list_test_kic_ids(_data()) == [101, 102, 105]


def test_kic_detail_includes_records_from_all_splits_and_marks_them():
    result = get_candidates_for_kic(_data(), 101)
    assert result["row_id"].tolist() == [0, 2, 7]
    assert result["data_split"].tolist() == ["train", "train", "test"]


def test_kic_detail_returns_only_test_records_from_legacy_helper():
    result = get_test_candidates_for_kic(_data(), 101)
    assert result["row_id"].tolist() == [7]
    assert result["data_split"].tolist() == ["test"]


def test_kic_detail_rejects_unknown_kic():
    with pytest.raises(KeyError, match="not present"):
        get_candidates_for_kic(_data(), 999)


def test_kic_detail_rejects_non_integer_kic():
    with pytest.raises(TypeError, match="integer"):
        get_candidates_for_kic(_data(), "101")
