"""ML training module for exoplanet classification."""
from .features import extract_features, FEATURE_GROUPS, CATALOG_FEATURES, get_feature_columns
from .model import train_model, evaluate_model, ModelBundle, TrainingConfig, scores, find_thresholds, get_feature_importance, check_sklearn_version, tune_hyperparameters, save_model, load_model

__all__ = [
    "extract_features",
    "FEATURE_GROUPS",
    "CATALOG_FEATURES",
    "get_feature_columns",
    "train_model",
    "evaluate_model",
    "ModelBundle",
    "TrainingConfig",
    "scores",
    "find_thresholds",
    "get_feature_importance",
    "check_sklearn_version",
    "tune_hyperparameters",
    "save_model",
    "load_model",
]