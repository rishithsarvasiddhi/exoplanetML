"""Tests for loading cached model features without re-extraction."""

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


from pathlib import Path
