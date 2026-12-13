"""Configuration for the local Streamlit dashboard."""

import os
from pathlib import Path

OUTPUT_DIR = Path(os.getenv("KEPLER_EXO_OUTPUT_DIR", "outputs"))
MODEL_PATH = OUTPUT_DIR / "exoplanet_rf.joblib"
CANDIDATE_COUNT = 5
