"""Tests for training module."""

import numpy as np
import pytest

from keppler_exo.training import (
    train_model,
    scores,
    find_thresholds,
    TrainingConfig,
    ModelBundle,
)


def test_training_config_defaults():
    """TrainingConfig should have sensible defaults."""
    config = TrainingConfig()

    assert config.n_estimators == 500
    assert config.max_depth is None
    assert config.min_samples_leaf == 1
    assert config.max_features == "sqrt"
    assert config.class_weight == "balanced"
    assert config.n_jobs == -1
    assert config.random_state == 42


def test_scores_returns_metrics():
    """scores should return metrics dict and probabilities."""
    np.random.seed(42)
    from sklearn.ensemble import RandomForestClassifier

    # Simple synthetic data
    X = np.random.randn(100, 10)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    metrics, probs = scores(model, X, y)

    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "PR-AUC" in metrics
    assert "ROC-AUC" in metrics
    assert len(probs) == len(y)
    assert np.all(probs >= 0) and np.all(probs <= 1)


def test_find_thresholds():
    """find_thresholds should return valid thresholds."""
    np.random.seed(42)
    y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.9, 0.8, 0.7, 0.3, 0.85, 0.15])

    thr_f1, thr_r90 = find_thresholds(y_prob, y_true)

    assert 0 <= thr_f1 <= 1
    assert 0 <= thr_r90 <= 1


def test_train_model():
    """train_model should train a valid model."""
    np.random.seed(42)
    from sklearn.ensemble import RandomForestClassifier
    X = np.random.randn(200, 20)
    y = (X[:, 0] + X[:, 1] + np.random.randn(200) * 0.1 > 0).astype(int)

    config = TrainingConfig(n_estimators=10, random_state=42)
    model = train_model(X, y, config)

    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 10

    # Should be able to predict
    preds = model.predict(X)
    assert len(preds) == len(y)


def test_model_bundle():
    """ModelBundle should store model and metadata."""
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(np.random.randn(50, 5), np.random.randint(0, 2, 50))

    bundle = ModelBundle(
        model=model,
        features=[f"feat_{i}" for i in range(5)],
        threshold=0.5,
        params={"n_estimators": 10},
        trained_on="test data"
    )

    assert bundle.model is model
    assert len(bundle.features) == 5
    assert bundle.threshold == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])