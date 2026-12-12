import numpy as np
import pandas as pd
import pytest

from keppler_exo.augmentation.augment import AugmentationConfig, augment_dataset
from keppler_exo.training.features import CATALOG_FEATURES, extract_features, get_feature_columns


def _views(n=4):
    rng = np.random.default_rng(7)
    return (
        rng.normal(1, 0.01, (n, 2001)).astype(np.float32),
        rng.normal(1, 0.01, (n, 201)).astype(np.float32),
        rng.normal(1, 0.01, (n, 201)).astype(np.float32),
        rng.normal(1, 0.01, (n, 201)).astype(np.float32),
    )


def _meta(n=4):
    return pd.DataFrame({"tce_period": np.full(n, 5.0), "tce_duration": np.full(n, 3.0)})


def test_augment_dataset_returns_consistent_provenance_when_no_augmentation_needed():
    G, L, O, E = _views()
    y = np.array([0, 0, 1, 1])
    train_idx = np.arange(4)

    result = augment_dataset(G, L, O, E, y, train_idx, _meta())

    assert len(result) == 7
    _, _, _, _, y_out, source_row, is_aug = result
    np.testing.assert_array_equal(y_out, y)
    np.testing.assert_array_equal(source_row, train_idx)
    np.testing.assert_array_equal(is_aug, np.zeros(4, dtype=bool))


def test_augment_dataset_balances_minority_class_and_tracks_parent_rows():
    G, L, O, E = _views()
    y = np.array([0, 0, 0, 1])
    train_idx = np.arange(4)

    result = augment_dataset(
        G, L, O, E, y, train_idx, _meta(),
        AugmentationConfig(flip_prob=0, max_local_shift=0, noise_factor=0),
    )

    _, _, _, _, y_out, source_row, is_aug = result
    assert len(result) == 7
    assert (y_out == 0).sum() == (y_out == 1).sum() == 3
    assert len(source_row) == len(is_aug) == len(y_out)
    assert is_aug.sum() == 2
    assert np.all(y[source_row[is_aug]] == 1)


def test_augment_dataset_fails_clearly_without_positive_examples():
    G, L, O, E = _views()
    y = np.zeros(4, dtype=int)
    with pytest.raises(ValueError, match="no positive planet samples"):
        augment_dataset(G, L, O, E, y, np.arange(4), _meta())


def test_catalog_features_are_excluded_by_default_and_opt_in():
    G, L, O, E = _views(2)
    meta = _meta(2).reindex(columns=list(_meta().columns) + CATALOG_FEATURES[2:])
    for col in CATALOG_FEATURES:
        meta[col] = 1.0

    baseline = extract_features(G, L, O, E, meta=meta)
    with_catalog = extract_features(G, L, O, E, meta=meta, include_catalog=True)

    assert not set(CATALOG_FEATURES).intersection(baseline.columns)
    assert set(CATALOG_FEATURES).issubset(with_catalog.columns)
    assert get_feature_columns() == [c for c in baseline.columns]
    assert set(CATALOG_FEATURES).issubset(get_feature_columns(include_catalog=True))
