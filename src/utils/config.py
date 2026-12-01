"""
YuleCast — Loader de configuration centralisé.

Deux sources, une seule vérité :
  - config/settings.yaml  → config applicative (features, modèle, split, seeds)
  - .env                  → secrets & infra (DB, MLflow, host/port)

Priorité de résolution (la plus haute gagne) :
    variables d'environnement > .env > settings.yaml > defaults

Reproductibilité : `apply_seed()` seede random + numpy + renvoie le seed
à propager à Spark et LightGBM. Un seul seed maître = run reproductible.
"""

from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Racine du projet = 3 niveaux au-dessus de ce fichier (src/utils/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


# ============================================================
# 1. Sous-modèles mappés sur settings.yaml
# ============================================================
class ProjectConfig(BaseModel):
    name: str = "yulecast"
    version: str = "0.1.0"
    seed: int = 42
    timezone: str = "Europe/Paris"


class RawPaths(BaseModel):
    sales: str = "data/raw/sales"
    weather: str = "data/raw/weather"
    promotions: str = "data/raw/promotions"


class PathsConfig(BaseModel):
    raw: RawPaths = Field(default_factory=RawPaths)
    interim: str = "data/interim"
    processed: str = "data/processed"
    synthetic: str = "data/synthetic"

    def resolve(self, relative: str) -> Path:
        """Transforme un chemin relatif du YAML en Path absolu."""
        return (PROJECT_ROOT / relative).resolve()


class SyntheticConfig(BaseModel):
    n_skus: int = 50
    n_stores: int = 3
    start_date: str = "2022-01-01"
    end_date: str = "2025-12-31"
    peak_months: list[int] = Field(default_factory=lambda: [11, 12])
    peak_multiplier: float = 2.8
    promo_uplift_min: float = 1.3
    promo_uplift_max: float = 2.2
    weather_sensitivity: float = 0.15
    noise_std: float = 0.10


class SparkConfig(BaseModel):
    master: str = "local[*]"
    driver_memory: str = "4g"
    shuffle_partitions: int = 8
    adaptive_enabled: bool = True


class FeaturesConfig(BaseModel):
    lags: list[int] = Field(default_factory=lambda: [1, 7, 14, 28, 365])
    rolling_windows: list[int] = Field(default_factory=lambda: [7, 14, 30, 90])
    promo_lookahead: list[int] = Field(default_factory=lambda: [7, 14])
    holiday_country: str = "FR"


class SplitConfig(BaseModel):
    train_end: str = "2024-12-31"
    val_end: str = "2025-06-30"


class ModelConfig(BaseModel):
    target: str = "units_sold"
    objective: str = "regression"
    metric: str = "rmse"
    num_leaves: int = 63
    learning_rate: float = 0.05
    n_estimators: int = 800
    early_stopping_round: int = 50
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 5
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])


class MetricsConfig(BaseModel):
    primary: str = "wmape"
    secondary: list[str] = Field(default_factory=lambda: ["rmse", "mape", "mase"])


class MLflowConfig(BaseModel):
    experiment_name: str = "yulecast-demand-forecast"
    model_name: str = "yulecast-lightgbm"
    production_stage: str = "Production"


class DriftConfig(BaseModel):
    method: str = "psi"
    threshold_warn: float = 0.10
    threshold_alert: float = 0.25
    reference_window_days: int = 90


class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    forecast_horizon_days: int = 30


# ============================================================
# 2. Config applicative (issue du YAML)
# ============================================================
class AppSettings(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    spark: SparkConfig = Field(default_factory=SparkConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


# ============================================================
# 3. Config infra / secrets (issue de .env + variables système)
# ============================================================
class EnvSettings(BaseSettings):
    """Secrets et réglages runtime. Ne va JAMAIS dans le YAML versionné."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_registry_uri: str = "http://localhost:5000"
    database_url: str = "postgresql://yulecast:yulecast@localhost:5432/yulecast"
    spark_master: str | None = None       # override YAML si défini
    spark_driver_memory: str | None = None
    app_host: str | None = None
    app_port: int | None = None
    app_env: str = "development"
    seed: int | None = None               # override YAML si défini
    log_level: str = "INFO"


# ============================================================
# 4. Objet fusionné exposé au reste du projet
# ============================================================
class Settings:
    """Wrapper unique : YAML (app) + .env (infra), avec overrides appliqués."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        raw = self._load_yaml(Path(config_path))
        self.app = AppSettings(**raw)
        self.env = EnvSettings()
        self._apply_overrides()
        self.root = PROJECT_ROOT

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            # Config par défaut tolérante : le projet tourne sans YAML
            return {}
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def _apply_overrides(self) -> None:
        """Les variables d'env écrasent le YAML quand elles sont présentes."""
        if self.env.spark_master:
            self.app.spark.master = self.env.spark_master
        if self.env.spark_driver_memory:
            self.app.spark.driver_memory = self.env.spark_driver_memory
        if self.env.app_host:
            self.app.api.host = self.env.app_host
        if self.env.app_port:
            self.app.api.port = self.env.app_port
        if self.env.seed is not None:
            self.app.project.seed = self.env.seed

    # --- Helpers chemins ---
    def path(self, relative: str) -> Path:
        return self.app.paths.resolve(relative)

    def ensure_dirs(self) -> None:
        """Crée les dossiers data/ s'ils manquent (idempotent)."""
        for rel in (
            self.app.paths.raw.sales,
            self.app.paths.raw.weather,
            self.app.paths.raw.promotions,
            self.app.paths.interim,
            self.app.paths.processed,
            self.app.paths.synthetic,
        ):
            self.path(rel).mkdir(parents=True, exist_ok=True)


# ============================================================
# 5. Singleton + seed global
# ============================================================
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Instance unique chargée une seule fois (cache process)."""
    return Settings()


def apply_seed(seed: int | None = None) -> int:
    """
    Seede les générateurs déterministes et renvoie le seed à propager
    à Spark (`spark.sql.execution.arrow.pyspark.enabled`) et LightGBM
    (`seed=...`). Un seul appel en entrée de pipeline suffit.
    """
    import numpy as np

    s = seed if seed is not None else get_settings().app.project.seed
    random.seed(s)
    np.random.seed(s)
    os.environ["PYTHONHASHSEED"] = str(s)
    return s