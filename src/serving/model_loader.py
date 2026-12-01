"""
YuleCast — Chargement des modèles depuis le MLflow Registry.

Stratégie robuste (MLflow >= 2.9, stages dépréciés) :
  - Résout la version 'Production' par ALIAS si présente ;
    sinon prend la DERNIÈRE version (max numérique) via search_model_versions.
  - Télécharge les 3 boosters quantile (model_p10/p50/p90.txt) du run associé.
  - Reconstruit les 3 Booster LightGBM (format texte natif, portable).
  - Charge le mapping catégoriel (promo_type -> code) pour encoder l'input.

Singleton : les modèles sont chargés UNE fois au démarrage de l'API.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import pandas as pd

from src.utils.config import get_settings

logger = logging.getLogger("yulecast.loader")


class ModelBundle:
    """Contient les 3 boosters quantile + le mapping catégoriel."""

    def __init__(self, models: dict[float, lgb.Booster], cat_mappings: dict):
        self.models = models
        self.cat_mappings = cat_mappings

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for alpha, model in self.models.items():
            out[f"p{int(alpha * 100)}"] = model.predict(X)
        for col in out.columns:
            out[col] = out[col].clip(lower=0.0)  # volumes >= 0
        return out


_bundle: ModelBundle | None = None


def _resolve_version(client: mlflow.MlflowClient, model_name: str) -> str:
    """Alias Production si présent, sinon dernière version (max numérique)."""
    try:
        mv = client.get_model_version_by_alias(model_name, "Production")
        logger.info("Alias 'Production' → %s v%s", model_name, mv.version)
        return mv.version
    except Exception:
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            raise RuntimeError(f"Aucune version du modèle '{model_name}' dans le Registry.")
        latest = max(versions, key=lambda v: int(v.version))
        logger.info("Pas d'alias Production → dernière version : %s v%s", model_name, latest.version)
        return latest.version


def load_bundle() -> ModelBundle:
    """Charge (une fois) les 3 quantiles + mappings depuis le Registry."""
    global _bundle
    if _bundle is not None:
        return _bundle

    settings = get_settings()
    mlflow.set_tracking_uri(settings.env.mlflow_tracking_uri)
    model_name = settings.app.mlflow.model_name
    client = mlflow.MlflowClient()

    # 1. Résoudre la version
    version = _resolve_version(client, model_name)

    # 2. Récupérer le run associé à cette version
    run_id = client.get_model_version(model_name, version).run_id

    # 3. Télécharger les artefacts requis dans un dossier temporaire
    required = ["model_p10.txt", "model_p50.txt", "model_p90.txt", "categorical_mappings.json"]
    tmp = Path(tempfile.mkdtemp(prefix="yulecast_model_"))
    try:
        for art in required:
            client.download_artifacts(run_id, art, str(tmp))
    except Exception as e:
        # diagnostic : lister ce que le run contient réellement
        listing = client.list_artifacts(run_id)
        names = [a.path for a in listing]
        raise RuntimeError(
            f"Artefact manquant dans le run {run_id[:8]} (v{version}). "
            f"Attendus : {required}. Présents : {names}. "
            f"→ Relance 'python -m src.training.train' pour régénérer les artefacts. "
            f"(détail : {e})"
        )

    # 4. Reconstruire les 3 boosters
    models = {
        0.1: lgb.Booster(model_file=str(tmp / "model_p10.txt")),
        0.5: lgb.Booster(model_file=str(tmp / "model_p50.txt")),
        0.9: lgb.Booster(model_file=str(tmp / "model_p90.txt")),
    }
    cat_mappings = pd.read_json(tmp / "categorical_mappings.json").to_dict()
    logger.info("✅ Bundle chargé | run=%s v%s | quantiles=%s", run_id[:8], version, list(models))

    _bundle = ModelBundle(models, cat_mappings)
    return _bundle


def get_bundle() -> ModelBundle:
    return load_bundle()