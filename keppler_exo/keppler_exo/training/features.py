"""Feature extraction from light curve views."""

import numpy as np
import pandas as pd
from numpy.random import Generator


# Slice definitions for local view analysis
CORE = slice(95, 106)              # bottom of the dip (11 bins)
SHOULDER = np.r_[85:91, 111:117]   # partway down the slopes
EDGE = np.r_[0:40, 161:201]        # flat baseline outside the dip
N_CORE = 11

# Feature group names
FEATURE_GROUPS = {
    "local": "local view points (50)",
    "global": "global view points (100)",
    "engineered": "engineered (11)",
}

# Catalog features from TCE table
PERIOD_FEATURE = "tce_period"

CATALOG_FEATURES = [
    "tce_period", "tce_duration", "tce_depth", "tce_model_snr", "tce_max_mult_ev",
    "tce_impact", "tce_prad", "tce_steff", "tce_slogg", "tce_sradius", "tce_num_transits"
]


def local_depth(V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Robust depth: baseline (edges) minus AVERAGE of the core bins.

    Returns:
        base, noise, depth
    """
    base = np.nanmedian(V[:, EDGE], axis=1)
    noise = np.nanstd(V[:, EDGE], axis=1)
    depth = base - np.nanmean(V[:, CORE], axis=1)
    return base, noise, depth


def rowcorr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise correlation coefficient."""
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / (np.sqrt((A**2).sum(1) * (B**2).sum(1)) + 1e-9)


def extract_features(
    G: np.ndarray,
    L: np.ndarray,
    O: np.ndarray,
    E: np.ndarray,
    rows: np.ndarray | None = None,
    meta: pd.DataFrame | None = None,
    include_catalog: bool = False,
    include_period_feature: bool = False,
) -> pd.DataFrame:
    """
    Extract engineered features from four views + catalog.

    Args:
        G, L, O, E: Global, local, odd, even views
        rows: Optional indices of TCEs to extract features for
        meta: Catalog metadata DataFrame
        include_catalog: Include all catalog-derived predictors
        include_period_feature: Include only tce_period as a direct predictor

    Returns:
        DataFrame with 161 light-curve features, plus the selected optional catalog predictors
    """
    if rows is not None:
        rows = np.asarray(rows)
        if len(G) != len(rows):
            G, L, O, E = G[rows], L[rows], O[rows], E[rows]
        if meta is not None and len(meta) != len(G):
            meta = meta.iloc[rows].reset_index(drop=True)
    elif meta is not None:
        meta = meta.reset_index(drop=True)

    n = len(G)

    # ---- A. Downsampled views ----
    # Local: 200 -> 50 (avg 4 bins)
    L50 = L[:, :200].reshape(n, 50, 4).mean(2)
    # Global: 2000 -> 100 (avg 20 bins)
    G100 = G[:, :2000].reshape(n, 100, 20).mean(2)

    views = pd.concat([
        pd.DataFrame(L50, columns=[f"local_{k}" for k in range(50)]),
        pd.DataFrame(G100, columns=[f"global_{k}" for k in range(100)])
    ], axis=1)

    # ---- B. Local shape features ----
    base, noise, depth = local_depth(L)
    shape = pd.DataFrame({
        "depth": depth,
        "noise": noise,
        "depth_snr": depth / (noise / np.sqrt(N_CORE) + 1e-9),  # how real is the dip?
        "width": (L50 < (base - 0.5 * depth)[:, None]).sum(1) / 50,  # fraction below half-depth
        "flatness": np.clip(
            (base - np.nanmean(L[:, SHOULDER], 1)) / (depth + 1e-9), -2, 3
        ),  # ~1 = U-shaped, lower = V-shaped
        "symmetry": rowcorr(L[:, :100], L[:, 101:][:, ::-1]),  # left vs mirrored right
    })

    # ---- C. Secondary eclipse (global view at phase ±0.5) ----
    if meta is not None and "tce_period" in meta.columns and "tce_duration" in meta.columns:
        P = meta.tce_period.values
        dur = meta.tce_duration.values / 24
        w = np.maximum(dur / P * 2001 / 2, 2)  # half-width in global bins
        b = np.arange(2001)
        # Bins near phase ±0.5 (half orbit away from transit)
        mask = np.minimum(b, 2000 - b)[None, :] <= w[:, None]
        g_med = np.median(G, 1)
        g_noise = 1.4826 * np.median(np.abs(G - g_med[:, None]), 1)
        sec_depth = g_med - (G * mask).sum(1) / mask.sum(1)
        shape["sec_depth"] = sec_depth
        shape["sec_snr"] = sec_depth / (g_noise / np.sqrt(mask.sum(1)) + 1e-9)
    else:
        shape["sec_depth"] = 0.0
        shape["sec_snr"] = 0.0

    # ---- D. Odd vs even transits ----
    _, n_o, d_o = local_depth(O)
    _, n_e, d_e = local_depth(E)
    shape["odd_depth"] = d_o
    shape["even_depth"] = d_e
    shape["oe_sig"] = np.abs(d_o - d_e) / np.sqrt(
        n_o**2 / N_CORE + n_e**2 / N_CORE + 1e-12
    )

    # ---- E. Optional catalog predictors ----
    if include_catalog:
        missing = [col for col in CATALOG_FEATURES if meta is None or col not in meta.columns]
        if missing:
            raise ValueError(f"Catalog features requested but metadata is missing columns: {missing}")
        cat = meta[CATALOG_FEATURES].reset_index(drop=True)
        return pd.concat([views, shape, cat], axis=1)

    if include_period_feature:
        if meta is None or PERIOD_FEATURE not in meta.columns:
            raise ValueError(
                f"Period feature requested but metadata is missing column: {PERIOD_FEATURE}"
            )
        period = meta[[PERIOD_FEATURE]].reset_index(drop=True)
        return pd.concat([views, shape, period], axis=1)

    return pd.concat([views, shape], axis=1)


def get_feature_options_for_model(feature_names: list[str]) -> tuple[bool, bool]:
    """Infer whether a saved model requires all catalog features or period only."""
    selected = set(feature_names)
    other_catalog_features = set(CATALOG_FEATURES) - {PERIOD_FEATURE}
    include_catalog = bool(selected & other_catalog_features)
    include_period_feature = PERIOD_FEATURE in selected and not include_catalog
    return include_catalog, include_period_feature


def get_feature_columns(
    include_catalog: bool = False,
    include_period_feature: bool = False,
) -> list[str]:
    """Return feature names for the selected catalog-feature configuration."""
    view_cols = [f"local_{k}" for k in range(50)] + [f"global_{k}" for k in range(100)]
    engineered = [
        "depth", "noise", "depth_snr", "width", "flatness", "symmetry",
        "sec_depth", "sec_snr", "odd_depth", "even_depth", "oe_sig"
    ]
    catalog = CATALOG_FEATURES if include_catalog else (
        [PERIOD_FEATURE] if include_period_feature else []
    )
    return view_cols + engineered + catalog