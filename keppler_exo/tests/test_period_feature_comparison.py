import numpy as np

from keppler_exo.scripts.compare_period_feature import _class_breakdown, _metrics


def test_metrics_include_confusion_counts():
    row = _metrics("baseline", np.array([0, 0, 1, 1]),
                   np.array([0.1, 0.8, 0.7, 0.2]), 0.5)
    assert (row["tn"], row["fp"], row["fn"], row["tp"]) == (1, 1, 1, 1)
    assert row["precision"] == 0.5
    assert row["recall"] == 0.5


def test_class_breakdown_uses_original_catalogue_labels():
    rows = _class_breakdown("period", np.array([0, 0, 1, 2]), np.array([1, 0, 0, 0]))
    assert [row["total"] for row in rows] == [2, 1, 1]
    assert [row["predicted_planet"] for row in rows] == [1, 0, 0]
