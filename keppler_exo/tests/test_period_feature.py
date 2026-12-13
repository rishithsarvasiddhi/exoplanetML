"""Tests for the opt-in orbital-period feature."""

import numpy as np
import pandas as pd
import pytest

from keppler_exo.training.features import (
    extract_features,
    get_feature_columns,
    get_feature_options_for_model,
)


def _views(n: int = 2):
    rng = np.random.default_rng(42)
    return (
        rng.normal(size=(n, 2001)).astype(np.float32),
        rng.normal(size=(n, 201)).astype(np.float32),
        rng.normal(size=(n, 201)).astype(np.float32),
        rng.normal(size=(n, 201)).astype(np.float32),
    )


def test_period_feature_is_opt_in_and_preserves_default_schema():
    assert len(get_feature_columns()) == 161
    assert len(get_feature_columns(include_period_feature=True)) == 162
    assert "tce_period" not in get_feature_columns()
    assert get_feature_columns(include_period_feature=True)[-1] == "tce_period"


def test_extract_features_adds_only_period_when_requested():
    views = _views()
    metadata = pd.DataFrame({
        "tce_period": [2.5, 17.25],
        "tce_duration": [3.0, 4.0],
    })

    frame = extract_features(*views, meta=metadata, include_period_feature=True)

    assert frame.columns[-1] == "tce_period"
    np.testing.assert_allclose(frame["tce_period"], [2.5, 17.25])
    assert len(frame.columns) == 162


def test_extract_features_requires_period_metadata_when_requested():
    views = _views()

    with pytest.raises(ValueError, match="tce_period"):
        extract_features(*views, include_period_feature=True)


def test_all_catalog_features_do_not_duplicate_period():
    views = _views()
    metadata = pd.DataFrame({
        "tce_period": [2.5, 17.25],
        "tce_duration": [3.0, 4.0],
        "tce_depth": [100.0, 200.0],
        "tce_model_snr": [10.0, 20.0],
        "tce_max_mult_ev": [8.0, 12.0],
        "tce_impact": [0.1, 0.2],
        "tce_prad": [1.0, 2.0],
        "tce_steff": [5000.0, 6000.0],
        "tce_slogg": [4.4, 4.2],
        "tce_sradius": [1.0, 1.2],
        "tce_num_transits": [20, 30],
    })

    frame = extract_features(
        *views, meta=metadata, include_catalog=True, include_period_feature=True
    )

    assert len(frame.columns) == 172
    assert list(frame.columns).count("tce_period") == 1



def test_saved_model_feature_options_distinguish_period_from_full_catalog():
    assert get_feature_options_for_model(get_feature_columns()) == (False, False)
    assert get_feature_options_for_model(
        get_feature_columns(include_period_feature=True)
    ) == (False, True)
    assert get_feature_options_for_model(get_feature_columns(include_catalog=True)) == (
        True,
        False,
    )
