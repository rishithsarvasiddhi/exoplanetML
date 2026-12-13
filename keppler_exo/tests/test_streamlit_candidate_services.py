"""Tests for local Streamlit candidate data and discovery services."""

import numpy as np
import pandas as pd
import pytest

from keppler_exo.streamlit_app.services.candidate_service import (
    get_candidate_views,
    sample_test_candidates,
)
from keppler_exo.streamlit_app.utils.data_loader import AppData, load_app_data


def _app_data() -> AppData:
    n_rows = 8
    kepid = np.array([101, 102, 103, 104, 105, 106, 107, 108])
    tce_num = np.array([1, 1, 1, 2, 1, 1, 2, 1])
    metadata = pd.DataFrame({
        "row_id": np.arange(n_rows),
        "kepid": kepid,
        "tce_plnt_num": tce_num,
        "tce_period": np.arange(n_rows, dtype=float) + 1,
    })
    views = {
        "global_view": np.ones((n_rows, 2001), dtype=np.float32),
        "local_view": np.ones((n_rows, 201), dtype=np.float32),
        "odd_view": np.ones((n_rows, 201), dtype=np.float32),
        "even_view": np.ones((n_rows, 201), dtype=np.float32),
        "label": np.array([0, 1, 0, 2, 0, 1, 2, 0]),
        "kepid": kepid,
        "tce_num": tce_num,
    }
    split = {
        "train": np.array([0, 1, 2]),
        "val": np.array([3, 4]),
        "test": np.array([5, 6, 7]),
        "y": np.array([1, 0, 1, 0, 1, 0, 0, 1]),
    }
    return AppData(metadata=metadata, views=views, split=split)


def test_sample_test_candidates_uses_only_test_rows():
    candidates = sample_test_candidates(_app_data(), n=2, random_state=7)

    assert len(candidates) == 2
    assert set(candidates["row_id"]).issubset({5, 6, 7})
    assert set(candidates["binary_label"]).issubset({0, 1})
    assert candidates["original_class"].notna().all()


def test_refresh_sampling_excludes_previously_shown_candidates():
    data = _app_data()
    first = sample_test_candidates(data, n=1, random_state=1)
    second = sample_test_candidates(
        data, n=1, exclude_row_ids=first["row_id"], random_state=1
    )

    assert first.iloc[0]["row_id"] != second.iloc[0]["row_id"]


def test_sampling_rejects_non_positive_count():
    with pytest.raises(ValueError, match="positive"):
        sample_test_candidates(_app_data(), n=0)


def test_sampling_reports_when_not_enough_unseen_candidates_remain():
    with pytest.raises(ValueError, match="unshown test candidates"):
        sample_test_candidates(_app_data(), n=2, exclude_row_ids=[5, 6])


def test_get_candidate_views_returns_single_row_for_test_candidate():
    views = get_candidate_views(_app_data(), 6)

    assert set(views) == {"global_view", "local_view", "odd_view", "even_view"}
    assert all(array.shape[0] == 1 for array in views.values())


def test_get_candidate_views_rejects_candidate_outside_test_split():
    with pytest.raises(KeyError, match="not part of the saved test split"):
        get_candidate_views(_app_data(), 0)


def test_get_candidate_views_rejects_non_integer_row_id():
    with pytest.raises(TypeError, match="integer"):
        get_candidate_views(_app_data(), "6")


def test_load_app_data_validates_metadata_view_alignment(tmp_path, monkeypatch):
    data = _app_data()
    (tmp_path / "kepler_meta.parquet").touch()
    np.savez(tmp_path / "kepler_views.npz", **data.views)
    np.savez(tmp_path / "kepler_split.npz", **data.split)
    monkeypatch.setattr(pd, "read_parquet", lambda _: data.metadata.copy())

    loaded = load_app_data(tmp_path)

    assert len(loaded.metadata) == 8
    np.testing.assert_array_equal(loaded.split["test"], [5, 6, 7])


def test_load_app_data_rejects_metadata_view_kic_mismatch(tmp_path, monkeypatch):
    data = _app_data()
    bad_metadata = data.metadata.copy()
    bad_metadata.loc[0, "kepid"] = 999
    (tmp_path / "kepler_meta.parquet").touch()
    np.savez(tmp_path / "kepler_views.npz", **data.views)
    np.savez(tmp_path / "kepler_split.npz", **data.split)
    monkeypatch.setattr(pd, "read_parquet", lambda _: bad_metadata)

    with pytest.raises(ValueError, match="KIC IDs do not align"):
        load_app_data(tmp_path)
