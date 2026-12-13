"""Tests for the Streamlit application configuration."""

from pathlib import Path

from keppler_exo.streamlit_app.config import CANDIDATE_COUNT, MODEL_PATH, OUTPUT_DIR


def test_dashboard_uses_local_outputs_by_default() -> None:
    assert OUTPUT_DIR == Path("outputs")
    assert MODEL_PATH == Path("outputs/exoplanet_rf.joblib")


def test_dashboard_candidate_batch_is_five() -> None:
    assert CANDIDATE_COUNT == 5
