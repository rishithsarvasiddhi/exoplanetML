"""Tests for the independent KIC-grouped evaluation protocol."""

import numpy as np

from keppler_exo.scripts.independent_grouped_evaluation import (
    VARIANTS,
    assert_group_disjoint,
    grouped_bootstrap_intervals,
    grouped_holdout,
    metric_values,
)


def test_variants_compare_expected_feature_configurations():
    assert VARIANTS["baseline_161"] == []
    assert len(VARIANTS["period_plus_four_166"]) == 5
    assert len(VARIANTS["period_plus_all_ten_172"]) == 11


def test_grouped_holdout_is_reproducible_and_kic_disjoint():
    groups = np.repeat(np.arange(100), 3)
    labels = np.tile([0, 1, 0], 100)
    indices = np.arange(len(labels))

    dev_a, holdout_a = grouped_holdout(indices, labels, groups, random_state=42)
    dev_b, holdout_b = grouped_holdout(indices, labels, groups, random_state=42)

    np.testing.assert_array_equal(dev_a, dev_b)
    np.testing.assert_array_equal(holdout_a, holdout_b)
    assert_group_disjoint(groups[dev_a], groups[holdout_a])
    assert len(np.unique(groups[holdout_a])) == 20


def test_group_disjoint_rejects_shared_kic():
    try:
        assert_group_disjoint(np.array([1, 2]), np.array([2, 3]))
    except ValueError as exc:
        assert "KIC leakage" in str(exc)
    else:
        raise AssertionError("Expected overlapping KIC groups to be rejected")


def test_metric_values_reports_confusion_matrix_and_auc():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.7, 0.9])
    result = metric_values(labels, probabilities, 0.5)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 0, 2)
    assert result["f1"] > 0.0
    assert result["pr_auc"] > 0.0
    assert result["roc_auc"] > 0.0


def test_cluster_bootstrap_returns_intervals_for_each_metric():
    groups = np.repeat(np.arange(20), 2)
    labels = np.tile([0, 1], 20)
    probabilities = np.tile([0.2, 0.8], 20)
    result = grouped_bootstrap_intervals(
        labels, probabilities, 0.5, groups, n_bootstrap=30, random_state=7
    )
    assert set(result["metric"]) == {
        "precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy"
    }
    assert (result["ci_95_lower"] <= result["ci_95_upper"]).all()
