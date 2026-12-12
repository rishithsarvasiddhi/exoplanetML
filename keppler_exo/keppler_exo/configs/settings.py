"""Project settings and configuration."""

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Data paths
    data_dir: Path = Field(default=Path("kepler_data"), description="Raw data directory")
    output_dir: Path = Field(default=Path("outputs"), description="Output directory")
    cache_dir: Path = Field(default=Path(".cache"), description="Cache directory")

    # Hugging Face dataset
    hf_repo_id: str = Field(
        default="nyu-planet-finders/kepler-raw-lightcurves",
        description="HF dataset repo ID"
    )
    hf_repo_type: str = Field(default="dataset", description="HF repo type")

    # Processing
    n_shards: int | None = Field(default=None, description="Limit number of shards to process")
    batch_size: int = Field(default=1000, description="Batch size for processing")

    # Splitting
    outer_splits: int = Field(default=7, description="Outer CV splits (test fraction)")
    inner_splits: int = Field(default=6, description="Inner CV splits (val fraction)")
    random_state: int = Field(default=42, description="Random seed")

    # Augmentation
    augment_flip_prob: float = Field(default=0.0, description="Flip probability")
    augment_max_shift: int = Field(default=3, description="Max local shift in bins")
    augment_noise_factor: float = Field(default=0.5, description="Noise factor")

    # Training
    n_estimators: int = Field(default=500, description="Number of trees")
    max_depth: int | None = Field(default=None, description="Max tree depth")
    min_samples_leaf: int = Field(default=1, description="Min samples per leaf")
    max_features: float | str = Field(default="sqrt", description="Max features per split")
    class_weight: str = Field(default="balanced", description="Class weight mode")

    # Threshold selection
    threshold_mode: str = Field(default="f1", description="Threshold mode: f1 or recall90")

    # Output
    save_model: bool = Field(default=True, description="Save trained model")
    model_path: Path = Field(default=Path("outputs/exoplanet_rf.joblib"), description="Model save path")

    class Config:
        env_prefix = "KEPLER_"
        case_sensitive = False


_settings: Settings | None = None


def get_settings() -> Settings:
    """Get cached settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings