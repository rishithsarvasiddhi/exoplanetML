"""Tests for candidate-level prediction service."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from keppler_exo.streamlit_app.services import prediction_service
from keppler_exo.streamlit_app.services.prediction_service import (
    predict_candidate,
    validate_prediction_features,
)
from keppler_exo.streamlit_app.services.candidate_service import CLASS_NAMES
from keppler_exo.streamlit_app.utils.data_loader import AppData
from keppler_exo.training import get_feature_columns


def _app_data() -> AppData:
    n_rows = 4
    kepid = np.array([101, 102, 103, 104])
    tce_num = np.array([1, 1, 2, 1])
    metadata = pd.DataFrame({
        "row_id": np.arange(n_rows),
        "kepid": kepid,
        "tce_plnt_num": tce_num,
        "tce_period": np.arange(n_rows, dtype=float) + 1,
        "tce_duration": np.ones(n_rows),
    })
    views = {
        "global_view": np.ones((n_rows, 2001), dtype=np.float32),
        "local_view": np.ones((n_rows, 201), dtype=np.float32),
        "odd_view": np.ones((n_rows, 201), dtype=np.float32),
        "even_view": np.ones((n_rows, 201), dtype=np.float32),
        "label": np.array([0, 1, 2, 0]),
        "kepid": kepid,
        "tce_num": tce_num,
    }
    split = {
        "train": np.array([0]),
        "val": np.array([1]),
        "test": np.array([2, 3]),
        "y": np.array([0, 1, 0, 1]),
    }
    return AppData(metadata=metadata, views=views, split=split)


class _FakeModel:
    classes_ = np.array([0, 1])

    def __init__(self, probability=0.8):
        self.probability = probability
        self.received = None

    def predict_proba(self, frame):
        self.received = frame
        return np.array([[1.0 - self.probability, self.probability]])


def _bundle(probability=0.8, threshold=0.6):
    return SimpleNamespace(
        model=_FakeModel(probability),
        features=get_feature_columns(),
        threshold=threshold,
    )


def test_predict_candidate_returns_probability_and_original_class(monkeypatch):
    bundle = _bundle(probability=0.8, threshold=0.6)
    expected_features = get_feature_columns()
    monkeypatch.setattr(
        prediction_service,
        "extract_features",
        lambda *args, **kwargs: pd.DataFrame([[0.0] * len(expected_features)],
                                             columns=expected_features),
    )

    result = predict_candidate(_app_data(), 2, bundle=bundle)

    assert result.row_id == 2
    assert result.kepid == 103
    assert result.tce_num == 2
    assert result.planet_probability == pytest.approx(0.8)
    assert result.predicted_label == 1
    assert result.predicted_class == "Planet candidate"
    assert result.threshold == pytest.approx(0.6)
    assert result.original_label == 2
    assert result.original_class == CLASS_NAMES[2]
    assert result.feature_count == 161
    assert list(bundle.model.received.columns) == expected_features



def test_predict_candidate_reconstructs_period_feature_model_schema(monkeypatch):
    expected_features = get_feature_columns(include_period_feature=True)
    bundle = _bundle()
    bundle.features = expected_features

    def fake_extract(*args, **kwargs):
        assert kwargs["include_catalog"] is False
        assert kwargs["include_period_feature"] is True
        return pd.DataFrame([[0.0] * len(expected_features)], columns=expected_features)

    monkeypatch.setattr(prediction_service, "extract_features", fake_extract)

    result = predict_candidate(_app_data(), 2, bundle=bundle)

    assert result.feature_count == 162
    assert list(bundle.model.received.columns) == expected_features


def test_predict_candidate_respects_saved_threshold(monkeypatch):
    bundle = _bundle(probability=0.55, threshold=0.6)
    columns = get_feature_columns()
    monkeypatch.setattr(
        prediction_service,
        "extract_features",
        lambda *args, **kwargs: pd.DataFrame([[0.0] * len(columns)], columns=columns),
    )

    result = predict_candidate(_app_data(), 3, bundle=bundle)

    assert result.predicted_label == 0
    assert result.predicted_class == "Non-planet"


def test_predict_candidate_rejects_row_outside_test_split():
    with pytest.raises(KeyError, match="not part of the saved test split"):
        predict_candidate(_app_data(), 0, bundle=_bundle())


def test_predict_candidate_loads_model_when_bundle_not_supplied(monkeypatch):
    bundle = _bundle()
    columns = get_feature_columns()
    monkeypatch.setattr(
        prediction_service,
        "extract_features",
        lambda *args, **kwargs: pd.DataFrame([[0.0] * len(columns)], columns=columns),
    )
    loaded_paths = []
    monkeypatch.setattr(
        prediction_service, "load_model",
        lambda path: loaded_paths.append(path) or bundle,
    )

    predict_candidate(_app_data(), 3, model_path="model.joblib")

    assert loaded_paths == ["model.joblib"]


def test_prediction_rejects_mismatched_feature_schema():
    with pytest.raises(ValueError, match="feature schema"):
        validate_prediction_features(["feature_a"], ["feature_b"])


def test_predict_candidate_rejects_invalid_threshold(monkeypatch):
    bundle = _bundle(threshold=1.5)
    columns = get_feature_columns()
    monkeypatch.setattr(
        prediction_service,
        "extract_features",
        lambda *args, **kwargs: pd.DataFrame([[0.0] * len(columns)], columns=columns),
    )

    with pytest.raises(ValueError, match="threshold"):
        predict_candidate(_app_data(), 3, bundle=bundle)
