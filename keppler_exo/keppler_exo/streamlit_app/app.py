"""Local Streamlit KIC catalogue and candidate prediction dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from keppler_exo.streamlit_app.config import MODEL_PATH, OUTPUT_DIR
from keppler_exo.streamlit_app.services import predict_candidate
from keppler_exo.streamlit_app.services.kic_service import (
    get_candidates_for_kic,
    list_kic_ids,
)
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
    "Search the complete local Kepler catalogue, inspect a star's TCE records, "
    "and run predictions on held-out test candidates."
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


def render_tce(data, candidate: pd.Series) -> None:
    row_id = int(candidate["row_id"])
    tce_num = int(candidate["tce_plnt_num"])
    split_name = str(candidate["data_split"])
    st.markdown(f"#### TCE {tce_num}")
    st.caption(f"{split_name.title()}-set record · Row {row_id}")

    metrics = st.columns(4)
    for column, (label, field, suffix) in zip(
        metrics,
        [
            ("Period", "tce_period", " days"),
            ("Duration", "tce_duration", " hours"),
            ("Transit depth", "tce_depth", ""),
            ("Model SNR", "tce_model_snr", ""),
        ],
    ):
        column.metric(label, format_value(candidate.get(field, np.nan), suffix))

    with st.expander(f"Inspect light curves · TCE {tce_num}", expanded=False):
        views = (
            ("Global view", "global_view"),
            ("Local view", "local_view"),
            ("Odd transit view", "odd_view"),
            ("Even transit view", "even_view"),
        )
        tabs = st.tabs([name for name, _ in views])
        for tab, (name, key) in zip(tabs, views):
            with tab:
                st.line_chart(pd.DataFrame({name: data.views[key][row_id]}), height=220)

    if split_name != "test":
        st.info(
            "Prediction is available only for held-out test-set TCEs. "
            "This record remains viewable, but no model prediction is run on it."
        )
        return

    prediction_key = str(row_id)
    if "predictions" not in st.session_state:
        st.session_state.predictions = {}

    if st.button(f"Predict TCE {tce_num}", key=f"predict_{row_id}", type="primary"):
        try:
            bundle = get_model(str(MODEL_PATH))
            st.session_state.predictions[prediction_key] = predict_candidate(
                data, row_id, bundle=bundle
            )
        except Exception as exc:
            st.error(f"Prediction failed for TCE {tce_num}: {exc}")

    prediction = st.session_state.predictions.get(prediction_key)
    if prediction is not None:
        st.markdown("**Prediction result**")
        probability_col, class_col, threshold_col = st.columns(3)
        probability_col.metric("Planet probability", f"{prediction.planet_probability:.1%}")
        class_col.markdown("**Model classification**")
        if prediction.predicted_label == 1:
            class_col.success(prediction.predicted_class)
        else:
            class_col.warning(prediction.predicted_class)
        threshold_col.markdown("**Saved decision threshold**")
        threshold_col.write(f"{prediction.threshold:.3f}")
        st.markdown("**Original catalog class**")
        st.write(prediction.original_class)
        st.caption(
            "The model's binary planet/non-planet output is distinct from the "
            "original catalog class (PC, AFP, or NTP)."
        )


try:
    data = get_app_data(str(OUTPUT_DIR))
    kic_ids = list_kic_ids(data)
except Exception as exc:
    st.error("The dashboard could not load its local Kepler data.")
    st.code("kepler_meta.parquet\nkepler_views.npz\nkepler_split.npz")
    st.exception(exc)
    st.stop()

selected_kic = st.query_params.get("kic")
if selected_kic is None:
    st.markdown("### KIC catalogue")
    st.caption(
        f"{len(kic_ids):,} unique KIC IDs in the complete local metadata catalogue "
        "(train, validation, and test records)."
    )
    search = st.text_input("Search KIC ID", placeholder="Enter a KIC ID")
    filtered_ids = [
        value for value in kic_ids if search.strip() in str(value)
    ] if search.strip() else kic_ids
    st.caption(f"{len(filtered_ids):,} matching KIC IDs")
    if not filtered_ids:
        st.info(
            "No KIC IDs in the loaded local metadata match that search. "
            "Check the digits or confirm the KIC is included in kepler_meta.parquet."
        )
    else:
        selected = st.selectbox(
            "KIC IDs", filtered_ids, format_func=lambda value: f"KIC {value:,}"
        )
        if st.button("Open KIC details", type="primary"):
            st.query_params["kic"] = str(int(selected))
            st.rerun()
else:
    # Keep this navigation control visible regardless of lookup success.
    if st.button("← Back to KIC catalogue"):
        st.query_params.clear()
        st.rerun()

    try:
        kepid = int(selected_kic)
        candidates = get_candidates_for_kic(data, kepid)
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
        st.stop()

    test_count = int((candidates["data_split"] == "test").sum())
    st.markdown(f"### KIC {kepid:,}")
    st.caption(
        f"{len(candidates)} TCE record(s) in the local catalogue; "
        f"{test_count} in the held-out test split. "
        "Each test-set TCE can be predicted independently."
    )

    for _, candidate in candidates.iterrows():
        render_tce(data, candidate)
        st.divider()

st.caption(
    "Local inference only · Uses the saved model and precomputed Kepler assets · "
    "No training, augmentation, or external data download is performed."
)
