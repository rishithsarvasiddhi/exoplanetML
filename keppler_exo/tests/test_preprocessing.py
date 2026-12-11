"""Tests for preprocessing module."""

import numpy as np
import pandas as pd
import pytest

from keppler_exo.preprocessing import clean_star, make_view, binned, COLS


def test_clean_star_removes_nan():
    """clean_star should remove NaN values."""
    # Create mock DataFrame rows for a star with enough data
    # Each row represents one quarter with arrays in cells (like parquet format)
    n = 200
    flux = np.array([1.0] * n)
    flux[50] = np.nan
    df = pd.DataFrame({
        "quarter": [1],
        "time": [np.linspace(0, 10, n)],
        "pdcsap_flux": [flux],
        "sap_quality": [np.array([0] * n)]
    })

    t_clean, f_clean = clean_star(df)

    assert t_clean is not None
    assert f_clean is not None
    assert len(t_clean) == n - 1
    assert len(f_clean) == n - 1
    assert not np.any(np.isnan(t_clean))
    assert not np.any(np.isnan(f_clean))


def test_clean_star_removes_inf():
    """clean_star should remove infinite values."""
    n = 200
    flux = np.array([1.0] * n)
    flux[50] = np.inf
    df = pd.DataFrame({
        "quarter": [1],
        "time": [np.linspace(0, 10, n)],
        "pdcsap_flux": [flux],
        "sap_quality": [np.array([0] * n)]
    })

    t_clean, f_clean = clean_star(df)

    assert t_clean is not None
    assert f_clean is not None
    assert len(t_clean) == n - 1
    assert len(f_clean) == n - 1
    assert not np.any(np.isinf(f_clean))


def test_make_view_creates_view():
    """make_view should create a phase-folded view."""
    phase = np.linspace(-1.25, 1.25, 1000)  # half_width = 1.25
    flux = 1 + 0.01 * np.sin(2 * np.pi * phase / 2.5)  # period = 2.5
    half_width = 1.25
    n_bins = 201

    view = make_view(phase, flux, half_width, n_bins)

    assert view is not None
    assert view.shape == (201,)
    assert not np.any(np.isnan(view))


def test_binned_downsamples():
    """binned should downsample array to target size."""
    phase = np.linspace(-1.25, 1.25, 1000)
    flux = np.random.randn(1000)
    half_width = 1.25
    n_bins = 100

    binned_arr = binned(phase, flux, half_width, n_bins)

    assert binned_arr is not None
    assert len(binned_arr) == 100


def test_binned_handles_non_divisible():
    """binned should handle arrays not evenly divisible."""
    phase = np.linspace(-1.25, 1.25, 1005)
    flux = np.random.randn(1005)
    half_width = 1.25
    n_bins = 100

    binned_arr = binned(phase, flux, half_width, n_bins)

    assert binned_arr is not None
    assert len(binned_arr) == 100


def test_COLS_constant():
    """COLS should contain expected columns."""
    assert "kepid" in COLS
    assert "quarter" in COLS
    assert "time" in COLS
    assert "pdcsap_flux" in COLS
    assert "sap_quality" in COLS


if __name__ == "__main__":
    pytest.main([__file__, "-v"])