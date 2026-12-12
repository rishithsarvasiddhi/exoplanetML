"""Regression tests for evaluation helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from keppler_exo.scripts.evaluate import (
    build_class_breakdown,
    predict_test_probabilities,
    validate_model_features,
)


def test_class_breakdown_uses_original_codes_when_a_class_is_absent():
    rows = build_class_breakdown(
        np.array([1, 1, 2, 2]),
        np.array([1, 0, 0, 1]),
    )

    assert [row["code"] for row in rows] == [1, 2]
    assert rows[0]["class"] == "AFP (astrophysical false positive)"
    assert rows[0]["count"] == 2
    assert rows[0]["predicted_planet"] == 1
    assert rows[0]["rate_percent"] == 50.0
    assert rows[1]["class"] == "NTP (non-transiting phenomenon)"


def test_class_breakdown_rejects_mismatched_array_lengths():
    with pytest.raises(ValueError, match="equal length"):
        build_class_breakdown(np.array([0, 1]), np.array([1]))


def test_class_breakdown_rejects_unknown_original_class_codes():
    with pytest.raises(ValueError, match="Unexpected original class codes"):
        build_class_breakdown(np.array([0, 3]), np.array([0, 1]))


def test_validate_model_features_accepts_matching_schema():
    validate_model_features(["feature_a", "feature_b"], ["feature_b", "feature_a"])


def test_validate_model_features_rejects_missing_and_unexpected_columns():
    with pytest.raises(ValueError, match="missing=.*feature_a.*unexpected=.*feature_c"):
        validate_model_features(["feature_a", "feature_b"], ["feature_b", "feature_c"])


def test_predict_test_probabilities_uses_model_from_saved_bundle():
    expected = np.array([0.8, 0.3])

    class FakeModel:
        def predict_proba(self, features):
            assert features == "test-features"
            return np.array([[0.2, 0.8], [0.7, 0.3]])

    bundle = SimpleNamespace(model=FakeModel())

    probabilities = predict_test_probabilities(bundle, "test-features")

    np.testing.assert_array_equal(probabilities, expected)
