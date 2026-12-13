"""Tests for the selected production feature schema and CLI defaults."""

import sys

from keppler_exo.training import CATALOG_FEATURES, get_feature_columns


def test_selected_model_feature_schema_has_all_eleven_catalog_predictors():
    features = get_feature_columns(include_catalog=True)
    baseline = get_feature_columns(include_catalog=False)

    assert len(baseline) == 161
    assert len(features) == 172
    assert features[: len(baseline)] == baseline
    assert features[len(baseline) :] == CATALOG_FEATURES
    assert len(CATALOG_FEATURES) == 11


def test_unified_train_cli_defaults_to_catalog_features(monkeypatch):
    from keppler_exo import __main__ as cli

    captured = {}

    def fake_train_main():
        captured["argv"] = sys.argv.copy()

    monkeypatch.setattr("keppler_exo.scripts.train.main", fake_train_main)
    monkeypatch.setattr(sys, "argv", ["keppler_exo", "train"])

    cli.main()

    assert "--light-curve-only" not in captured["argv"]
    assert "--include-catalog-features" not in captured["argv"]


def test_unified_train_cli_can_select_light_curve_baseline(monkeypatch):
    from keppler_exo import __main__ as cli

    captured = {}

    def fake_train_main():
        captured["argv"] = sys.argv.copy()

    monkeypatch.setattr("keppler_exo.scripts.train.main", fake_train_main)
    monkeypatch.setattr(sys, "argv", ["keppler_exo", "train", "--light-curve-only"])

    cli.main()

    assert "--light-curve-only" in captured["argv"]
