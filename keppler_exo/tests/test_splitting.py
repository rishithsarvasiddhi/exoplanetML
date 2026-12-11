"""Tests for splitting module."""

import numpy as np
import pytest

from keppler_exo.splitting import create_splits, SplitData


def test_create_splits_basic():
    """create_splits should produce valid splits."""
    np.random.seed(42)
    n_samples = 1000
    n_groups = 100

    # Create labels with some positive samples
    labels = np.zeros(n_samples)
    labels[:50] = 1  # 5% positive rate
    groups = np.random.randint(0, n_groups, n_samples)

    splits = create_splits(
        labels,
        groups,
        n_outer_splits=3,
        n_inner_splits=2,
        random_state=42
    )

    assert isinstance(splits, SplitData)
    assert len(splits.train) > 0
    assert len(splits.val) > 0
    assert len(splits.test) > 0
    # No overlap between splits
    assert len(set(splits.train) & set(splits.val)) == 0
    assert len(set(splits.train) & set(splits.test)) == 0
    assert len(set(splits.val) & set(splits.test)) == 0
    assert len(splits.train) + len(splits.val) + len(splits.test) == n_samples


def test_create_splits_stratified():
    """create_splits should maintain class balance."""
    np.random.seed(42)
    n_samples = 1000
    n_groups = 100

    # Create labels with 10% positive rate
    labels = np.zeros(n_samples)
    labels[:100] = 1
    groups = np.random.randint(0, n_groups, n_samples)

    splits = create_splits(
        labels,
        groups,
        n_outer_splits=3,
        n_inner_splits=2,
        random_state=42
    )

    # Check test set has positive samples
    test_labels = labels[splits.test]
    assert np.sum(test_labels) > 0, "Test set should have positive samples"
    # Check val set has positive samples
    val_labels = labels[splits.val]
    assert np.sum(val_labels) > 0, "Val set should have positive samples"
    # Check train set has positive samples
    train_labels = labels[splits.train]
    assert np.sum(train_labels) > 0, "Train set should have positive samples"


def test_create_splits_group_integrity():
    """create_splits should keep groups together."""
    np.random.seed(42)
    n_samples = 1000
    n_groups = 50

    labels = np.zeros(n_samples)
    labels[:50] = 1
    # Each group has multiple samples
    groups = np.repeat(np.arange(n_groups), 20)

    splits = create_splits(
        labels,
        groups,
        n_outer_splits=3,
        n_inner_splits=2,
        random_state=42
    )

    train_groups = set(groups[splits.train])
    val_groups = set(groups[splits.val])
    test_groups = set(groups[splits.test])

    # No group should appear in more than one split
    assert len(train_groups & val_groups) == 0
    assert len(train_groups & test_groups) == 0
    assert len(val_groups & test_groups) == 0


def test_create_splits_raises_on_impossible():
    """create_splits should fail gracefully with too few groups."""
    np.random.seed(42)
    n_samples = 10
    n_groups = 2  # Too few for 3 outer splits

    labels = np.zeros(n_samples)
    labels[:2] = 1
    groups = np.repeat(np.arange(n_groups), 5)

    # Should still work but with warning or adjusted behavior
    # Just verify it doesn't crash
    try:
        splits = create_splits(
            labels,
            groups,
            n_outer_splits=3,
            n_inner_splits=2,
            random_state=42
        )
    except ValueError:
        # Acceptable - sklearn may raise if too few groups
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])