"""
YuleCast — API FastAPI de prédiction de demande.

Sert la version 'Production' du modèle du MLflow Registry.
Renvoie pour chaque jour de l'horizon : P10 / P50 / P90 + une suggestion de
stock de sécurité (= P90, pour éviter la rupture).

FEATURES EN INFERENCE : le point délicat d'une API de prévision est de
recalculer les features (lags, rolling, promo, météo...) pour les jours FUTURS
sans fuite. Pour la démo, on reconstruit les features à partir du feature
store (dernières valeurs connues) — en production, on brancherait un feature
store temps réel (Feast) + un flux météo/promo planifié.

USAGE :
    uvicorn src.serving.app:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.serving.model_loader import get_bundle
from src.serving.schemas import ForecastPoint, ForecastRequest, ForecastResponse
from src.training.dataset import CATEGORICAL_COLS, NON_FEATURE_COLS, load_feature_store
from src.utils.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("yulecast.api")

# état partagé chargé au démarrage
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle + le feature store UNE fois au démarrage."""
    logger.info("Démarrage API — chargement du modèle...")
    _state["bundle"] = get_bundle()
    _state["fs"] = load_feature_store()
    _state["feature_cols"] = [c for c in _state["fs"].columns if c not in NON_FEATURE_COLS]
    logger.info("✅ API prête | %d features", len(_state["feature_cols"]))
    yield
    _state.clear()


app = FastAPI(
    title="YuleCast — Demand Forecast API",
    version="0.1.0",
    description="Prévision de demande retail (Spark + LightGBM + MLflow)",
    lifespan=lifespan,
)


def _encode_promo_type(value: str, mappings: dict) -> int:
    """Applique le mapping catégoriel figé au train (inconnu -> -1)."""
    return mappings.get("promo_type", {}).get(value, -1)


def _build_future_features(fs: pd.DataFrame, store_id: str, sku_id: str,
                           horizon: int) -> pd.DataFrame:
    """
    Reconstruit les features pour les `horizon` jours suivant la dernière
    date connue de la série. APPROCHE DÉMO : on prolonge avec les dernières
    valeurs de niveau (roll_mean) et on recalcule la saisonnalité calendrier.
    En prod : feature store temps réel + prévisions météo + calendrier promo.
    """
    series = fs[(fs["store_id"] == store_id) & (fs["sku_id"] == sku_id)].sort_values("date")
    if series.empty:
        raise HTTPException(status_code=404, detail=f"Série inconnue : {store_id}/{sku_id}")

    last = series.iloc[-1]
    last_date = last["date"]
    # niveau de base = moyenne 30j la plus récente (proxy du niveau courant)
    base_level = last["roll_mean_30"] if not pd.isna(last["roll_mean_30"]) else last["units_sold"]

    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    rows = []
    for d in future_dates:
        rows.append({
            "date": d, "store_id": store_id, "sku_id": sku_id,
            # saisonnalité (recalculable sans fuite)
            "day_of_week": d.dayofweek, "day_of_month": d.day, "month": d.month,
            "quarter": d.quarter, "week_of_year": d.isocalendar().week,
            "day_of_year": d.dayofyear, "is_weekend": int(d.dayofweek >= 5),
            # niveau courant reconduit (hypothèse stationnaire courte)
            "roll_mean_7": base_level, "roll_mean_14": base_level,
            "roll_mean_30": base_level, "roll_mean_90": base_level,
            "roll_std_7": 0.0, "roll_std_14": 0.0, "roll_std_30": 0.0, "roll_std_90": 0.0,
            "lag_1": base_level, "lag_7": base_level, "lag_14": base_level,
            "lag_28": base_level, "lag_365": base_level,
            # météo/promo : neutre (pas de plan fourni en démo)
            "is_promo": 0, "discount_pct": 0.0, "discount_depth": 0.0,
            "promo_type": "none", "days_since_last_promo": 999,
            "days_until_next_promo": 999, "is_pre_promo_7d": 0, "is_pre_promo_14d": 0,
            "temp_max_c": 12.0, "temp_min_c": 5.0, "precipitation_mm": 0.0,
            "humidity_pct": 70.0, "temp_amplitude": 7.0, "temp_mean": 8.5,
            "is_rainy": 0, "temp_dev_from_normal": 0.0, "cold_anomaly": 0.0,
            "heat_anomaly": 0.0, "promo_x_cold": 0.0, "promo_x_heat": 0.0,
            "discount_x_cold": 0.0,
        })
    df = pd.DataFrame(rows)
    # features cycliques
    import math
    for src, period in [("month", 12.0), ("day_of_week", 7.0),
                        ("day_of_year", 365.25), ("week_of_year", 52.18)]:
        angle = 2 * math.pi * (df[src].astype("float64") / period)
        df[f"{src}_sin"] = np.sin(angle)
        df[f"{src}_cos"] = np.cos(angle)
    xmas = pd.to_datetime(df["date"].dt.year.astype("string") + "-12-25")
    diff = (xmas - df["date"]).dt.days
    df["days_to_christmas"] = np.minimum(diff.abs(), 365 - diff.abs())
    df["is_christmas_season"] = ((df["month"] == 12) & (df["day_of_month"] <= 24)).astype("int")
    return df


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "bundle" in _state}


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest) -> ForecastResponse:
    bundle = _state["bundle"]
    feature_cols = _state["feature_cols"]

    future = _build_future_features(_state["fs"], req.store_id, req.sku_id, req.horizon_days)

    # encodage catégoriel avec le mapping figé au train
    for col in CATEGORICAL_COLS:
        if col in future.columns:
            future[col] = future[col].map(bundle.cat_mappings.get(col, {})).fillna(-1).astype("int32")

    X = future[feature_cols]
    preds = bundle.predict(X)

    points = [
        ForecastPoint(
            date=future.iloc[i]["date"].strftime("%Y-%m-%d"),
            p10=round(float(preds.iloc[i]["p10"]), 1),
            p50=round(float(preds.iloc[i]["p50"]), 1),
            p90=round(float(preds.iloc[i]["p90"]), 1),
            stock_safety_suggestion=round(float(preds.iloc[i]["p90"]), 1),
        )
        for i in range(len(future))
    ]
    return ForecastResponse(
        store_id=req.store_id, sku_id=req.sku_id,
        model_version="production", n_features=len(feature_cols),
        forecasts=points,
    )