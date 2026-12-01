"""
YuleCast — Entraînement LightGBM + suivi MLflow + registre de modèle.

Ce que ce script fait, dans l'ordre :
    1. Split temporel anti-fuite (via dataset.prepare_all)
    2. Entraîne un LightGBM (régression quantile P10/P50/P90 pour intervalles)
    3. Log dans MLflow : params (config+seed), metrics (WMAPE/RMSE/MAPE/MASE),
       artefacts (feature importance, modèle), et le modèle lui-même
    4. Enregistre le modèle dans le MLflow Model Registry (versioning)

MÉTRIQUES (orientées business retail) :
    - WMAPE (primaire) : somme(|erreur|) / somme(réel). Robuste au zéro,
      s'interprète comme "% d'erreur sur la masse vendue" → parle au métier.
    - RMSE : pénalise les grosses erreurs (ruptures de stock coûteuses).
    - MAPE : ignoré sur les jours à volume nul (division par ~0).
    - MASE : erreur relative à un prédicteur naïf (lag-7). <1 = bat le naïf.

INTERVALLES DE CONFIANCE : on entraîne 3 modèles quantile (objective
'quantile', alpha = 0.1 / 0.5 / 0.9). Le P50 est la prévision centrale,
[P10, P90] l'intervalle → dimensionnement du stock de sécurité en aval.

REPRODUCTIBILITÉ : seed unique (config) propagé à LightGBM ; le split est
déterministe ; MLflow capture params + env + code.

USAGE :
    python -m src.training.train
"""

from __future__ import annotations

import logging
import os

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd

from src.training.dataset import prepare_all
from src.utils.config import apply_seed, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("yulecast.train")


# ============================================================
# Métriques métier
# ============================================================
def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else float("nan")


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0  # évite la division par zéro
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def mase(y_true: np.ndarray, y_pred: np.ndarray, naive: np.ndarray) -> float:
    """
    Mean Absolute Scaled Error. naive = prédiction naïve (ex. lag_7).
    MASE < 1  → le modèle bat le naïf ; > 1 → il est pire.
    """
    denom = np.mean(np.abs(y_true - naive))
    return float(np.mean(np.abs(y_true - y_pred)) / denom) if denom > 0 else float("nan")


# ============================================================
# Entraînement d'un modèle quantile
# ============================================================
def train_quantile(X_train, y_train, X_val, y_val, alpha: float, seed: int, params: dict):
    """Entraîne un LightGBM de régression quantile (alpha = 0.1/0.5/0.9)."""
    lgb_params = {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "num_leaves": params.num_leaves,
        "learning_rate": params.learning_rate,
        "feature_fraction": params.feature_fraction,
        "bagging_fraction": params.bagging_fraction,
        "bagging_freq": params.bagging_freq,
        "seed": seed,
        "verbosity": -1,
    }
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    model = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=params.n_estimators,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(params.early_stopping_round, verbose=False),
                   lgb.log_evaluation(period=0)],
    )
    return model


# ============================================================
# Main
# ============================================================
def main() -> None:
    settings = get_settings()
    seed = apply_seed()
    cfg = settings.app
    target = cfg.model.target

    mlflow.set_tracking_uri(settings.env.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    # 1. Données (split anti-fuite + encodage)
    X, y, cat_mappings = prepare_all(target)

    with mlflow.start_run(run_name="yulecast-lightgbm-quantile"):
        # --- params traçés (reproductibilité) ---
        mlflow.log_params({
            "seed": seed,
            "train_end": cfg.split.train_end,
            "val_end": cfg.split.val_end,
            "num_leaves": cfg.model.num_leaves,
            "learning_rate": cfg.model.learning_rate,
            "n_estimators": cfg.model.n_estimators,
            "target": target,
            "n_features": X["train"].shape[1],
        })
        mlflow.set_tag("project", "yulecast")
        mlflow.set_tag("model_family", "lightgbm-quantile")

        # --- 2. Entraîne les 3 quantiles ---
        models = {}
        for alpha in cfg.model.quantiles:
            logger.info("Entraînement quantile alpha=%.1f ...", alpha)
            models[alpha] = train_quantile(
                X["train"], y["train"], X["val"], y["val"], float(alpha), seed, cfg.model)

        central = models[0.5]  # P50 = prévision centrale

        # --- 3. Métriques sur le TEST (hold-out, jamais vu) ---
        y_test = y["test"].to_numpy()
        pred_p50 = central.predict(X["test"], num_iteration=central.best_iteration)
        pred_p10 = models[0.1].predict(X["test"], num_iteration=models[0.1].best_iteration)
        pred_p90 = models[0.9].predict(X["test"], num_iteration=models[0.9].best_iteration)
        pred_p50 = np.clip(pred_p50, 0, None)  # volumes >= 0

        naive = X["test"]["lag_7"].to_numpy()  # prédicteur naïve hebdo
        rmse = float(np.sqrt(np.mean((y_test - pred_p50) ** 2)))
        metrics = {
            "wmape": wmape(y_test, pred_p50),
            "rmse": rmse,
            "mape": mape(y_test, pred_p50),
            "mase": mase(y_test, pred_p50, naive),
        }
        mlflow.log_metrics({k: round(v, 4) for k, v in metrics.items() if not np.isnan(v)})
        logger.info("MÉTRIQUES TEST | %s", {k: round(v, 4) for k, v in metrics.items()})

        # couverture de l'intervalle de confiance (le réel tombe-t-il dans [P10,P90] ?)
        coverage = float(np.mean((y_test >= pred_p10) & (y_test <= pred_p90)))
        mlflow.log_metric("interval_coverage_p10_p90", round(coverage, 4))
        logger.info("Couverture intervalle [P10,P90] = %.1f%% (cible ~80%%)", coverage * 100)

        # --- feature importance (interprétabilité) ---
        imp = pd.DataFrame({
            "feature": X["train"].columns,
            "importance": central.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False)
        imp.head(20).to_csv("feature_importance.csv", index=False)
        mlflow.log_artifact("feature_importance.csv")
        logger.info("TOP features : %s", ", ".join(imp["feature"].head(8).tolist()))

        # --- 4. Logge les 3 boosters en artefacts portables (format texte LGBM) ---
        # + le P50 au Registry (versioning canonical).
        for alpha, model in models.items():
            fname = f"model_p{int(alpha*100)}.txt"
            model.save_model(fname, num_iteration=model.best_iteration)
            mlflow.log_artifact(fname)

        mlflow.lightgbm.log_model(
            central,
            name="model",
            registered_model_name=cfg.mlflow.model_name,
        )
        logger.info("✅ Modèle '%s' (P50) + 3 quantiles enregistrés.", cfg.mlflow.model_name)

        # sauvegarde des mappings catégoriels (indispensables au serving)
        import json
        pd.Series(cat_mappings).to_json("categorical_mappings.json")
        mlflow.log_artifact("categorical_mappings.json")


if __name__ == "__main__":
    main()