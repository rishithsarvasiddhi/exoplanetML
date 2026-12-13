import numpy as np
import pandas as pd
import pytest

from keppler_exo.scripts.audit_catalog_features import build_catalog_audit
from keppler_exo.training.features import CATALOG_FEATURES


def _metadata():
    data = {name: np.arange(8, dtype=float) for name in CATALOG_FEATURES}
    data["tce_depth"] = [1, 2, 3, 4, 5, 6, 7, 8]
    data["tce_period"][2] = np.nan
    return pd.DataFrame(data)


def test_audit_uses_only_supplied_training_indices():
    metadata = _metadata()
    labels = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    report = build_catalog_audit(metadata, labels, np.array([0, 1, 2, 3]))

    assert set(report["feature"]) == set(CATALOG_FEATURES)
    period = report.set_index("feature").loc["tce_period"]
    assert period["missing_count"] == 1
    assert period["preliminary_review_level"] == "Lower"
    assert "mutual_information_train" in report.columns


def test_audit_rejects_missing_catalog_columns():
    metadata = _metadata().drop(columns=["tce_prad"])
    with pytest.raises(ValueError, match="tce_prad"):
        build_catalog_audit(metadata, np.array([0, 0, 1, 1, 2, 2, 0, 1]), np.arange(4))


def test_audit_rejects_invalid_train_indices():
    with pytest.raises(ValueError, match="outside"):
        build_catalog_audit(_metadata(), np.array([0, 0, 1, 1, 2, 2, 0, 1]), np.array([9]))
