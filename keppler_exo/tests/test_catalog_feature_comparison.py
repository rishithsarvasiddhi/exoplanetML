"""Tests for the four-feature catalog ablation experiment."""

import numpy as np
import pandas as pd

from keppler_exo.scripts.compare_catalog_features import (
    FOCUS_FEATURES,
    VARIANTS,
    _feature_audit,
    _metrics,
)


def test_ablation_variants_cover_each_feature_and_all_four():
    assert VARIANTS["period_only"] == []
    for feature in FOCUS_FEATURES:
        assert VARIANTS[f"period_{feature.removeprefix('tce_')}"] == [feature]
    assert VARIANTS["period_all_four"] == FOCUS_FEATURES


def test_feature_audit_reports_missingness_and_unique_values():
    frame = pd.DataFrame({
        "label": [0, 0, 1, 1, 1, 0],
        "tce_duration": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
        "tce_depth": [10, 20, 30, 40, 50, 60],
        "tce_model_snr": [3, 4, 5, 6, 7, 8],
        "tce_num_transits": [1, 1, 2, 2, 3, 3],
    })
    audit = _feature_audit(frame).set_index("feature")
    assert audit.loc["tce_duration", "missing_count_train"] == 1
    assert audit.loc["tce_duration", "unique_values_train"] == 5
    assert audit.loc["tce_depth", "missing_rate_train"] == 0.0


def test_metrics_returns_confusion_counts_and_threshold():
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.8, 0.7, 0.9])
    result = _metrics("test", y, probability, 0.5)
    assert result["threshold"] == 0.5
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 0, 2)
    assert result["recall"] == 1.0
