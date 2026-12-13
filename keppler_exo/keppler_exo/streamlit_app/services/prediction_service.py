"""Candidate-level inference using the saved model bundle."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from keppler_exo.streamlit_app.services.candidate_service import (
    CLASS_NAMES,
    get_candidate_views,
)
from keppler_exo.streamlit_app.utils.data_loader import AppData
from keppler_exo.training import (
    CATALOG_FEATURES,
    ModelBundle,
    extract_features,
    get_feature_columns,
    load_model,
)


@dataclass(frozen=True)
class CandidatePrediction:
    """Model output and catalog context for one test-set TCE."""

    row_id: int
    kepid: int
    tce_num: int
    planet_probability: float
    predicted_label: int
    predicted_class: str
    threshold: float
    original_label: int
    original_class: str
    feature_count: int


def validate_prediction_features(
    model_features: list[str], available_features: list[str]
) -> None:
    """Require the extracted feature schema to match the saved model exactly."""
    expected, available = set(model_features), set(available_features)
    missing = sorted(expected - available)
    unexpected = sorted(available - expected)
    if missing or unexpected:
        raise ValueError(
            "Prediction feature schema does not match the saved model "
            f"(missing={missing}, unexpected={unexpected})."
        )


def predict_candidate(
    data: AppData,
    row_id: int,
    *,
    bundle: ModelBundle | None = None,
    model_path: str | Path = "outputs/exoplanet_rf.joblib",
) -> CandidatePrediction:
    """Predict one candidate from the saved test split without retraining.

    A preloaded bundle may be supplied by the caller (for example, via
    Streamlit resource caching) to avoid loading the model for every request.
    """
    views = get_candidate_views(data, row_id)
    metadata = data.metadata.iloc[[row_id]].reset_index(drop=True)

    if bundle is None:
        model_bundle = load_model(model_path)
    else:
        model_bundle = bundle

    model_features = list(model_bundle.features)
    if not model_features:
        raise ValueError("The saved model bundle does not contain its feature list.")

    catalog_columns = set(CATALOG_FEATURES) - {"tce_period"}
    include_catalog = bool(set(model_features) & catalog_columns)
    include_period_feature = "tce_period" in model_features and not include_catalog
    feature_frame = extract_features(
        views["global_view"],
        views["local_view"],
        views["odd_view"],
        views["even_view"],
        meta=metadata,
        include_catalog=include_catalog,
        include_period_feature=include_period_feature,
    )

    available_features = list(feature_frame.columns)
    validate_prediction_features(model_features, available_features)
    X_candidate = (
        feature_frame.loc[:, model_features]
        .replace([np.inf, -np.inf], np.nan)
        .astype(np.float32)
    )

    classes = list(model_bundle.model.classes_)
    if 1 not in classes:
        raise ValueError("The saved model does not contain the positive class (1).")
    positive_index = classes.index(1)
    probability = float(model_bundle.model.predict_proba(X_candidate)[0, positive_index])
    threshold = float(model_bundle.threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Model threshold must be between 0 and 1; got {threshold}.")

    prediction = int(probability >= threshold)
    original_label = int(data.views["label"][row_id])
    if original_label not in CLASS_NAMES:
        raise ValueError(f"Unexpected original catalog class code: {original_label}")

    return CandidatePrediction(
        row_id=int(row_id),
        kepid=int(metadata.iloc[0]["kepid"]),
        tce_num=int(metadata.iloc[0]["tce_plnt_num"]),
        planet_probability=probability,
        predicted_label=prediction,
        predicted_class="Planet candidate" if prediction == 1 else "Non-planet",
        threshold=threshold,
        original_label=original_label,
        original_class=CLASS_NAMES[original_label],
        feature_count=len(model_features),
    )
