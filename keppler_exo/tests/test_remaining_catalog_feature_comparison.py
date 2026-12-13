"""Tests for the remaining catalog-feature ablation experiment."""

import numpy as np
import pandas as pd

from keppler_exo.scripts.compare_remaining_catalog_features import (
    BASE_CATALOG_FEATURES,
    REMAINING_FEATURES,
    VARIANTS,
    _feature_audit,
    _metrics,
)


def test_variants_add_remaining_features_to_period_plus_four_baseline():
    assert VARIANTS["period_plus_four"] == []
    for feature in REMAINING_FEATURES:
        assert VARIANTS[f"period_plus_four_{feature.removeprefix('tce_')}"] == [feature]
    assert VARIANTS["period_plus_all_ten"] == REMAINING_FEATURES
    assert len(BASE_CATALOG_FEATURES) == 4
    assert len(VARIANTS) == 8


def test_feature_audit_reports_missingness_and_unique_values():
    frame = pd.DataFrame({
        "label": [0, 0, 1, 1, 1, 0],
        "tce_max_mult_ev": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
        "tce_impact": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "tce_prad": [1, 2, 3, 4, 5, 6],
        "tce_steff": [5000, 5100, 5200, 5300, 5400, 5500],
        "tce_slogg": [4.1, 4.2, 4.3, 4.4, 4.5, 4.6],
        "tce_sradius": [0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
    })
    audit = _feature_audit(frame).set_index("feature")
    assert audit.loc["tce_max_mult_ev", "missing_count_train"] == 1
    assert audit.loc["tce_max_mult_ev", "unique_values_train"] == 5
    assert audit.loc["tce_impact", "missing_rate_train"] == 0.0


def test_metrics_returns_confusion_counts_and_threshold():
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.8, 0.7, 0.9])
    result = _metrics("test", y, probability, 0.5)
    assert result["threshold"] == 0.5
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 0, 2)
    assert result["recall"] == 1.0
