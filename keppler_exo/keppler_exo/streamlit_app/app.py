"""Local Streamlit dashboard for exploring held-out Kepler TCE candidates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from keppler_exo.streamlit_app.config import CANDIDATE_COUNT, MODEL_PATH, OUTPUT_DIR
from keppler_exo.streamlit_app.services import predict_candidate, sample_test_candidates
from keppler_exo.streamlit_app.utils.data_loader import load_app_data
from keppler_exo.training import load_model


st.set_page_config(page_title="Kepler Exoplanet Explorer", page_icon="🪐", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(ellipse at top, #14213d 0%, #090e1b 55%, #070a12 100%); }
    [data-testid="stMetric"] {
        background: rgba(25, 39, 68, .72);
        border: 1px solid rgba(130, 170, 230, .18);
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🪐 Kepler Exoplanet Explorer")
st.caption(
    "Explore held-out Kepler Threshold-Crossing Events (TCEs) and inspect "
    "predictions from the saved Random Forest model."
)
st.info(
    "Each entry is one TCE candidate, not necessarily a unique star. "
    "A KIC ID can appear more than once when a star has multiple TCEs."
)


@st.cache_data(show_spinner="Loading local Kepler data...")
def get_app_data(output_dir: str):
    return load_app_data(output_dir)


@st.cache_resource(show_spinner="Loading saved model...")
def get_model(model_path: str):
    return load_model(model_path)


def format_value(value: object, suffix: str = "") -> str:
    if pd.isna(value):
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}{suffix}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.4g}{suffix}"
    return str(value)


def render_candidate(data, bundle, candidate: pd.Series) -> None:
    row_id = int(candidate["row_id"])
    prediction = predict_candidate(data, row_id, bundle=bundle)

    st.divider()
    heading, probability = st.columns([3, 1])
    with heading:
        st.subheader(f"KIC {prediction.kepid:,} · TCE {prediction.tce_num}")
        st.caption(f"Candidate row {prediction.row_id} · {prediction.feature_count} model features")
    with probability:
        st.metric("Planet probability", f"{prediction.planet_probability:.1%}")

    metrics = st.columns(4)
    metric_fields = [
        ("Period", "tce_period", " days"),
        ("Duration", "tce_duration", " hours"),
        ("Transit depth", "tce_depth", ""),
        ("Model SNR", "tce_model_snr", ""),
    ]
    for column, (label, field, suffix) in zip(metrics, metric_fields):
        column.metric(label, format_value(candidate.get(field, np.nan), suffix))

    result_col, catalog_col, threshold_col = st.columns(3)
    result_col.markdown("**Model classification**")
    if prediction.predicted_label == 1:
        result_col.success(prediction.predicted_class)
    else:
        result_col.warning(prediction.predicted_class)
    catalog_col.markdown("**Original catalog class**")
    catalog_col.write(prediction.original_class)
    threshold_col.markdown("**Saved decision threshold**")
    threshold_col.write(f"{prediction.threshold:.3f}")

    with st.expander("Inspect the four light-curve views", expanded=False):
        views = (
            ("Global view", "global_view"),
            ("Local view", "local_view"),
            ("Odd transit view", "odd_view"),
            ("Even transit view", "even_view"),
        )
        tabs = st.tabs([name for name, _ in views])
        for tab, (name, key) in zip(tabs, views):
            with tab:
                values = data.views[key][row_id]
                st.line_chart(pd.DataFrame({name: values}), height=220)
    st.caption(
        "The model output is a binary planet/non-planet prediction. "
        "The catalog class (PC, AFP, or NTP) is shown separately for reference."
    )


try:
    data = get_app_data(str(OUTPUT_DIR))
    bundle = get_model(str(MODEL_PATH))
except Exception as exc:
    st.error("The dashboard could not load its local data or saved model.")
    st.write("Check that these files exist in your project's outputs folder:")
    st.code(
        "kepler_meta.parquet\n"
        "kepler_views.npz\n"
        "kepler_split.npz\n"
        "exoplanet_rf.joblib"
    )
    st.exception(exc)
    st.stop()

if "shown_candidate_ids" not in st.session_state:
    st.session_state.shown_candidate_ids = []
if "candidate_rows" not in st.session_state:
    st.session_state.candidate_rows = None
if "candidate_notice" not in st.session_state:
    st.session_state.candidate_notice = ""

refresh = st.button("↻ Show another set of candidates", type="primary")
if refresh or st.session_state.candidate_rows is None:
    try:
        candidates = sample_test_candidates(
            data,
            n=CANDIDATE_COUNT,
            exclude_row_ids=st.session_state.shown_candidate_ids,
        )
    except ValueError:
        st.session_state.shown_candidate_ids = []
        candidates = sample_test_candidates(data, n=CANDIDATE_COUNT)
        st.session_state.candidate_notice = (
            "You reached the end of the current candidate cycle. "
            "A fresh set is now being shown."
        )
    st.session_state.candidate_rows = candidates
    st.session_state.shown_candidate_ids.extend(candidates["row_id"].astype(int).tolist())

if st.session_state.candidate_notice:
    st.info(st.session_state.candidate_notice)
    st.session_state.candidate_notice = ""

st.markdown(f"### Candidate set · {CANDIDATE_COUNT} test-set TCEs")
st.caption(
    f"Showing {len(st.session_state.candidate_rows)} candidates sampled from the saved test split. "
    "Refreshing avoids candidates already shown in this browsing cycle."
)

for _, candidate_row in st.session_state.candidate_rows.iterrows():
    try:
        render_candidate(data, bundle, candidate_row)
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not generate a prediction for row {candidate_row.get('row_id')}: {exc}")

st.divider()
st.caption(
    "Local inference only · Uses the saved model and precomputed Kepler assets · "
    "No training, augmentation, or external data download is performed."
)
