"""Data augmentation for balancing planet/non-planet classes."""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from numpy.random import Generator


@dataclass
class AugmentationConfig:
    """Configuration for data augmentation."""
    flip_prob: float = 0.0
    max_local_shift: int = 3  # bins
    noise_factor: float = 0.5  # fraction of original noise to add
    random_state: int = 42


# Slice indices for noise measurement
EDGE = 40  # first/last 40 bins of local view = flat part


def edge_noise(v: np.ndarray) -> float:
    """Noise level of a local/odd/even view, measured on its flat edges."""
    return np.nan_to_num(np.nanstd(np.concatenate([v[:EDGE], v[-EDGE:]])))


def global_noise(v: np.ndarray) -> float:
    """Robust noise level of a global view (MAD-based)."""
    return np.nan_to_num(1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))))


def shift_pad(v: np.ndarray, s: int) -> np.ndarray:
    """
    Shift a local view by s bins, filling the gap with the edge value.
    No wrap-around for local views.
    """
    if s == 0:
        return v.copy()
    out = np.roll(v, s)
    if s > 0:
        out[:s] = v[0]
    else:
        out[s:] = v[-1]
    return out


def augment_single(
    g: np.ndarray,
    l: np.ndarray,
    o: np.ndarray,
    e: np.ndarray,
    period: float,
    duration: float,
    rng: Generator,
    config: AugmentationConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Augment a single TCE's four views.

    Args:
        g, l, o, e: Global, local, odd, even views
        period: Orbital period in days
        duration: Transit duration in days
        rng: Random number generator
        config: Augmentation configuration

    Returns:
        Augmented (g, l, o, e) views
    """
    g, l, o, e = g.copy(), l.copy(), o.copy(), e.copy()

    # 1. Flip (50% chance) - a transit looks the same backwards
    if rng.random() < config.flip_prob:
        g, l, o, e = g[::-1].copy(), l[::-1].copy(), o[::-1].copy(), e[::-1].copy()

    # 2. Small time shift - same TIME shift in every view
    # Convert local shift to global shift based on bin sizes
    s_loc = rng.integers(-config.max_local_shift, config.max_local_shift + 1)
    bin_loc = 2 * min(2 * duration, period / 2) / 201
    bin_glob = period / 2001
    s_glob = int(round(s_loc * bin_loc / bin_glob))

    # Global view wraps (full orbit), local views pad
    g = np.roll(g, s_glob)
    l, o, e = shift_pad(l, s_loc), shift_pad(o, s_loc), shift_pad(e, s_loc)

    # 3. Add noise - half of this TCE's own noise level
    g = g + rng.normal(0, config.noise_factor * global_noise(g), g.shape)
    l = l + rng.normal(0, config.noise_factor * edge_noise(l), l.shape)
    o = o + rng.normal(0, config.noise_factor * edge_noise(o), o.shape)
    e = e + rng.normal(0, config.noise_factor * edge_noise(e), e.shape)

    return g.astype(np.float32), l.astype(np.float32), o.astype(np.float32), e.astype(np.float32)


def augment_dataset(
    G: np.ndarray,
    L: np.ndarray,
    O: np.ndarray,
    E: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    meta: pd.DataFrame,
    config: AugmentationConfig | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Augment planet class to match non-planet count in training set.

    Args:
        G, L, O, E: All views arrays (global, local, odd, even)
        y: Binary labels (1=planet, 0=non-planet)
        train_idx: Training indices
        meta: Catalog metadata with tce_period, tce_duration columns
        config: Augmentation configuration

    Returns:
        (G_aug, L_aug, O_aug, E_aug, y_aug, kepid_aug, source_row, is_aug)
    """
    if config is None:
        config = AugmentationConfig()

    rng = np.random.default_rng(config.random_state)

    tr_pos = train_idx[y[train_idx] == 1]  # planet indices in training
    tr_neg = train_idx[y[train_idx] == 0]  # non-planet indices in training

    n_needed = len(tr_neg) - len(tr_pos)
    if n_needed <= 0:
        # Already balanced (or positive-majority): return originals and aligned provenance.
        return (
            G[train_idx].copy(), L[train_idx].copy(), O[train_idx].copy(), E[train_idx].copy(),
            y[train_idx].copy(), train_idx.copy(), np.zeros(len(train_idx), dtype=bool)
        )

    if len(tr_pos) == 0:
        raise ValueError(
            "Cannot balance the training set: it contains non-planet samples but no "
            "positive planet samples to augment."
        )

    # Sample parent planets with replacement to create needed copies.
    parents = rng.choice(tr_pos, size=n_needed, replace=True)

    # Generate augmented copies
    Ga, La, Oa, Ea = [], [], [], []
    for i in parents:
        g, l, o, e = augment_single(
            G[i], L[i], O[i], E[i],
            meta.tce_period.iat[i], meta.tce_duration.iat[i] / 24,
            rng, config
        )
        Ga.append(g); La.append(l); Oa.append(o); Ea.append(e)

    Ga = np.stack(Ga); La = np.stack(La); Oa = np.stack(Oa); Ea = np.stack(Ea)

    # Combine original + augmented
    source_row = np.concatenate([train_idx, parents])
    is_aug = np.r_[np.zeros(len(train_idx), bool), np.ones(n_needed, bool)]

    G_aug = np.concatenate([G[train_idx], Ga])
    L_aug = np.concatenate([L[train_idx], La])
    O_aug = np.concatenate([O[train_idx], Oa])
    E_aug = np.concatenate([E[train_idx], Ea])
    y_aug = np.r_[y[train_idx], np.ones(n_needed, dtype=int)]

    return G_aug, L_aug, O_aug, E_aug, y_aug, source_row, is_aug