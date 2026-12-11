"""Tests for augmentation module."""

import numpy as np
import pytest

from keppler_exo.augmentation import (
    augment_single,
    augment_dataset,
    AugmentationConfig,
    edge_noise,
    global_noise,
    shift_pad
)
from numpy.random import default_rng


def test_augment_single_flip():
    """augment_single should flip light curves."""
    np.random.seed(42)
    g = np.random.randn(2001)
    l = np.random.randn(201)
    o = np.random.randn(201)
    e = np.random.randn(201)
    period = 2.5
    duration = 0.1
    rng = default_rng(42)
    config = AugmentationConfig(flip_prob=1.0, max_local_shift=0, noise_factor=0.0)

    aug_g, aug_l, aug_o, aug_e = augment_single(g, l, o, e, period, duration, rng, config)

    # Should be flipped (reversed)
    assert np.allclose(aug_g, g[::-1])
    assert np.allclose(aug_l, l[::-1])
    assert np.allclose(aug_o, o[::-1])
    assert np.allclose(aug_e, e[::-1])


def test_augment_single_shift():
    """augment_single should shift light curves."""
    np.random.seed(42)
    g = np.random.randn(2001)
    l = np.random.randn(201)
    o = np.random.randn(201)
    e = np.random.randn(201)
    period = 2.5
    duration = 0.1
    rng = default_rng(42)
    config = AugmentationConfig(flip_prob=0.0, max_local_shift=1, noise_factor=0.0)

    aug_g, aug_l, aug_o, aug_e = augment_single(g, l, o, e, period, duration, rng, config)

    # Shifted arrays should have same shape
    assert aug_l.shape == l.shape
    assert aug_g.shape == g.shape


def test_augment_single_noise():
    """augment_single should add noise."""
    np.random.seed(42)
    g = np.random.randn(2001)
    l = np.random.randn(201)
    o = np.random.randn(201)
    e = np.random.randn(201)
    period = 2.5
    duration = 0.1
    rng = default_rng(42)
    config = AugmentationConfig(flip_prob=0.0, max_local_shift=0, noise_factor=0.5)

    aug_g, aug_l, aug_o, aug_e = augment_single(g, l, o, e, period, duration, rng, config)

    # Noisy arrays should be close but not identical
    assert aug_l.shape == l.shape
    assert aug_g.shape == g.shape
    assert not np.allclose(aug_l, l, atol=1e-2)
    assert not np.allclose(aug_g, g, atol=1e-2)


def test_edge_noise():
    """edge_noise should measure noise on edges."""
    v = np.ones(201)
    v[10:30] = 1.01  # transit in middle
    noise = edge_noise(v)
    # Edge noise should be near 0 since edges are flat
    assert noise < 0.01


def test_global_noise():
    """global_noise should measure robust noise."""
    v = np.ones(2001)
    v += np.random.normal(0, 0.001, 2001)
    noise = global_noise(v)
    assert noise > 0


def test_shift_pad():
    """shift_pad should shift and pad edges."""
    v = np.arange(10, dtype=float)
    shifted = shift_pad(v, 2)
    assert shifted.shape == v.shape
    assert shifted[0] == 0  # pad with edge value
    assert shifted[1] == 0
    assert shifted[2] == 0  # first real value


def test_augmentation_config_defaults():
    """AugmentationConfig should have sensible defaults."""
    config = AugmentationConfig()

    assert config.flip_prob == 0.5
    assert config.max_local_shift == 3
    assert config.noise_factor == 0.5
    assert config.random_state == 42


if __name__ == "__main__":
    pytest.main([__file__, "-v"])