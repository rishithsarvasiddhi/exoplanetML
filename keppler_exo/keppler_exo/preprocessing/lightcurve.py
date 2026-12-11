"""Light curve cleaning and view generation for Kepler data."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import binned_statistic


# Columns to load from light curve parquet files
COLS = ["kepid", "quarter", "time", "pdcsap_flux", "sap_quality"]

# Label mapping
LABELS = {"PC": 0, "AFP": 1, "NTP": 2}


def clean_star(rows: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Join all quarters of one star into a single clean, flattened light curve.

    Args:
        rows: DataFrame rows for a single star with columns [time, pdcsap_flux, sap_quality]

    Returns:
        Tuple of (time_array, flux_array) or (None, None) if insufficient data
    """
    ts, fs = [], []
    for _, r in rows.sort_values("quarter").iterrows():
        t = np.asarray(r["time"], dtype=float)
        f = np.asarray(r["pdcsap_flux"], dtype=float)
        q = np.asarray(r["sap_quality"])

        # 1. Drop flagged / missing readings
        good = (q == 0) & np.isfinite(t) & np.isfinite(f)
        t, f = t[good], f[good]

        if len(f) < 100:
            continue

        # 2. Normalize brightness to 1.0
        f = f / np.median(f)

        # 3. ~2-day running median = slow drift
        trend = median_filter(f, size=97, mode="nearest")

        ts.append(t)
        # 4. Remove drift, keep short dips
        fs.append(f / trend)

    if not ts:
        return None, None
    return np.concatenate(ts), np.concatenate(fs)


def make_view(
    phase: np.ndarray,
    flux: np.ndarray,
    half_width: float,
    n_bins: int
) -> np.ndarray | None:
    """
    Bin folded flux into n_bins points between -half_width and +half_width days.

    Scales so baseline = 0 and deepest dip = -1.
    """
    stat, _, _ = binned_statistic(
        phase, flux, statistic="median",
        bins=n_bins, range=(-half_width, half_width)
    )
    idx = np.arange(n_bins)
    ok = np.isfinite(stat)
    if ok.sum() < 2:
        return None
    stat = np.interp(idx, idx[ok], stat[ok])  # fill empty bins from neighbours
    stat -= np.median(stat)                    # baseline -> 0
    depth = np.abs(stat.min())
    return stat / depth if depth > 0 else stat


def binned(
    phase: np.ndarray,
    flux: np.ndarray,
    half_width: float,
    n_bins: int
) -> np.ndarray | None:
    """Median-bin folded flux WITHOUT scaling (raw values)."""
    if len(flux) == 0:
        return None
    stat, _, _ = binned_statistic(
        phase, flux, statistic="median",
        bins=n_bins, range=(-half_width, half_width)
    )
    idx = np.arange(n_bins)
    ok = np.isfinite(stat)
    if ok.sum() < 2:
        return None
    return np.interp(idx, idx[ok], stat[ok])


def views_for_tce(
    t: np.ndarray,
    f: np.ndarray,
    period: float,
    t0: float,
    duration_hours: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate global and local views for a TCE.

    Returns:
        (global_view, local_view) - both 2001 and 201 bins respectively
    """
    phase = (t - t0 + 0.5 * period) % period - 0.5 * period
    g = make_view(phase, f, period / 2, 2001)                    # whole orbit
    dur = duration_hours / 24
    l = make_view(phase, f, min(2 * dur, period / 2), 201)       # zoom on transit
    return g, l


def views_for_tce_oe(
    t: np.ndarray,
    f: np.ndarray,
    period: float,
    t0: float,
    duration_hours: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Generate global + local + odd-transit + even-transit views.

    Returns:
        (global, local, odd, even) or None if any view fails
    """
    phase = (t - t0 + 0.5 * period) % period - 0.5 * period
    g = make_view(phase, f, period / 2, 2001)
    hw = min(2 * duration_hours / 24, period / 2)

    local_raw = binned(phase, f, hw, 201)
    if g is None or local_raw is None:
        return None

    # Scale odd & even with the SAME baseline/depth as the combined local view
    base = np.median(local_raw)
    depth = abs((local_raw - base).min()) or 1.0

    def scale(v: np.ndarray | None) -> np.ndarray:
        return (v - base) / depth if v is not None else np.full(201, np.nan)

    n = np.round((t - t0) / period).astype(int)        # which transit each point belongs to
    odd = (n % 2 == 1)
    return (
        g,
        scale(local_raw),
        scale(binned(phase[odd], f[odd], hw, 201)),
        scale(binned(phase[~odd], f[~odd], hw, 201))
    )