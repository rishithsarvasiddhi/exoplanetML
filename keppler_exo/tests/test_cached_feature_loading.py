"""Tests for loading cached model features without re-extraction."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from keppler_exo.scripts.train import load_cached_features


def _frame(labels=(0, 1, 0, 1), extra=()):
    data = {"feature_a": np.arange(len(labels), dtype=float), "label": labels}
    for column in extra:
        data[column] = 1
    return pd.DataFrame(data)


def test_load_cached_features_reads_all_splits_and_optional_augmented_file(tmp_path, monkeypatch):
    frames = {
        "features_train.parquet": _frame(),
        "features_val.parquet": _frame(),
        "features_test.parquet": _frame(),
        "features_train_aug.parquet": _frame(),
    }
    for name in frames:
        (tmp_path / name).touch()
    monkeypatch.setattr(pd, "read_parquet", lambda path: frames[Path(path).name].copy())

    loaded = load_cached_features(tmp_path, ["feature_a"])

    assert set(loaded) == {"train", "val", "test", "train_aug"}
    assert len(loaded["train_aug"]) == 4


def test_load_cached_features_requires_all_evaluation_splits(tmp_path, monkeypatch):
    (tmp_path / "features_train.parquet").touch()
    monkeypatch.setattr(pd, "read_parquet", lambda path: _frame())

    with pytest.raises(FileNotFoundError, match="features_val.parquet"):
        load_cached_features(tmp_path, ["feature_a"], include_augmented=False)


def test_load_cached_features_rejects_missing_columns(tmp_path, monkeypatch):
    for name in ("train", "val", "test"):
        (tmp_path / f"features_{name}.parquet").touch()
    monkeypatch.setattr(pd, "read_parquet", lambda path: _frame().drop(columns=["feature_a"]))

    with pytest.raises(ValueError, match="feature_a"):
        load_cached_features(tmp_path, ["feature_a"], include_augmented=False)


def test_load_cached_features_rejects_mixed_feature_schemas(tmp_path, monkeypatch):
    for name in ("train", "val", "test"):
        (tmp_path / f"features_{name}.parquet").touch()

    def read_parquet(path):
        frame = _frame()
        if Path(path).name == "features_test.parquet":
            frame["unexpected"] = 1
        return frame

    monkeypatch.setattr(pd, "read_parquet", read_parquet)

    with pytest.raises(ValueError, match="incompatible feature schema"):
        load_cached_features(tmp_path, ["feature_a"], include_augmented=False)


def test_load_cached_features_rejects_non_binary_labels(tmp_path, monkeypatch):
    for name in ("train", "val", "test"):
        (tmp_path / f"features_{name}.parquet").touch()
    monkeypatch.setattr(
        pd, "read_parquet",
        lambda path: _frame(labels=(0, 1, 2, 1)),
    )

    with pytest.raises(ValueError, match="binary 0/1"):
        load_cached_features(tmp_path, ["feature_a"], include_augmented=False)



from keppler_exo.scripts.train import load_original_test_labels


def _write_original_split(tmp_path):
    views_path = tmp_path / "views.npz"
    split_path = tmp_path / "split.npz"
    np.savez(
        views_path,
        label=np.array([0, 1, 2, 0, 1]),
        kepid=np.array([11, 12, 13, 14, 15]),
    )
    np.savez(split_path, test=np.array([1, 2, 4]))
    return views_path, split_path


def test_load_original_test_labels_aligns_cached_rows(tmp_path):
    views_path, split_path = _write_original_split(tmp_path)
    cached_test = pd.DataFrame({"kepid": [12, 13, 15], "label": [1, 0, 1]})

    labels = load_original_test_labels(views_path, split_path, cached_test)

    np.testing.assert_array_equal(labels, [1, 2, 1])


def test_load_original_test_labels_rejects_reordered_cached_rows(tmp_path):
    views_path, split_path = _write_original_split(tmp_path)
    cached_test = pd.DataFrame({"kepid": [13, 12, 15], "label": [0, 1, 1]})

    with pytest.raises(ValueError, match="do not match"):
        load_original_test_labels(views_path, split_path, cached_test)


def test_load_original_test_labels_requires_kepid_column(tmp_path):
    views_path, split_path = _write_original_split(tmp_path)
    cached_test = pd.DataFrame({"label": [1, 0, 1]})

    with pytest.raises(ValueError, match="kepid"):
        load_original_test_labels(views_path, split_path, cached_test)


def test_load_original_test_labels_rejects_row_count_mismatch(tmp_path):
    views_path, split_path = _write_original_split(tmp_path)
    cached_test = pd.DataFrame({"kepid": [12, 13], "label": [1, 0]})

    with pytest.raises(ValueError, match="different row counts"):
        load_original_test_labels(views_path, split_path, cached_test)
