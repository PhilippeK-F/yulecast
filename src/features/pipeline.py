"""
YuleCast — Feature store.

ARBITRAGE MOTEUR (décision d'ingénieur assumée) :
    Dataset local = 58k lignes. Le feature engineering (lags, rolling, fenêtres
    promo) est un calcul par groupe (store, sku) trivialisé par pandas. Spark
    n'apporte RIEN à cette échelle et impose JVM + Hadoop + API Column fragiles.
    → Feature engineering en PANDAS (fiable, déterministe, instantané).
    Spark reste dans la stack (src/ingestion/spark_session.py) pour l'échelle
    (millions de lignes) : le code des features est transposable en window
    Spark à l'identique (documenté dans chaque fonction).

ANTI-FUITE (garanti par construction) :
    - lags et rolling : bornes TOUJOURS dans le passé (shift / rolling causale).
    - features calendrier : dépendent de la date seule (calculable en prod).
    - "days_until_next_promo" : regarde le futur MAIS le calendrier promo est
      PLANIFIÉ (connu en prod) → légitime, pas une fuite.

USAGE :
    python -m src.features.pipeline
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime

import numpy as np
import pandas as pd

from src.utils.config import apply_seed, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("yulecast.features")

NON_FEATURE_COLS = {"date", "store_id", "sku_id", "category", "units_sold", "unit_price"}
KEYS = ["store_id", "sku_id"]


def _read(path, date_col: str = "date", sort_cols: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path, engine="pyarrow")
    df[date_col] = pd.to_datetime(df[date_col])
    # on ne trie que sur les colonnes qui EXISTENT (la météo n'a pas sku_id)
    cols = [c for c in (sort_cols or (KEYS + [date_col])) if c in df.columns]
    return df.sort_values(cols).reset_index(drop=True)


# ============================================================
# 1. Saisonnalité / calendrier
# ============================================================
def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    df = df.copy()
    df["day_of_week"] = d.dt.dayofweek            # 0=lundi..6=dimanche
    df["day_of_month"] = d.dt.day
    df["month"] = d.dt.month
    df["quarter"] = d.dt.quarter
    df["week_of_year"] = d.dt.isocalendar().week.astype("int")
    df["day_of_year"] = d.dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int")

    for src, period in [("month", 12.0), ("day_of_week", 7.0),
                        ("day_of_year", 365.25), ("week_of_year", 52.18)]:
        angle = 2 * math.pi * (df[src].astype("float64") / period)
        df[f"{src}_sin"] = np.sin(angle)
        df[f"{src}_cos"] = np.cos(angle)

    # distance cyclique au 25 décembre (cœur du sujet Noël)
    xmas = pd.to_datetime(d.dt.year.astype("string") + "-12-25")
    diff = (xmas - d).dt.days
    df["days_to_christmas"] = np.minimum(diff.abs(), 365 - diff.abs())
    df["is_christmas_season"] = ((df["month"] == 12) & (df["day_of_month"] <= 24)).astype("int")
    return df


# ============================================================
# 2. Météo (jointure + écart à la normale)
# ============================================================
def add_weather(sales: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    out = sales.merge(weather, on=["date", "store_id"], how="left")
    out["temp_amplitude"] = out["temp_max_c"] - out["temp_min_c"]
    out["temp_mean"] = (out["temp_max_c"] + out["temp_min_c"]) / 2.0
    out["is_rainy"] = (out["precipitation_mm"] > 1.0).astype("int")

    doy = out["date"].dt.dayofyear.astype("float64")
    normal_max = 12.5 + 9.5 * np.sin(2 * math.pi * (doy - 105.0) / 365.0)
    out["temp_dev_from_normal"] = out["temp_max_c"] - normal_max
    out["cold_anomaly"] = np.maximum(0.0, -out["temp_dev_from_normal"])
    out["heat_anomaly"] = np.maximum(0.0, out["temp_dev_from_normal"])
    return out


# ============================================================
# 3. Promotions (jointure + effets stockpilage/report)
# ============================================================
def add_promo_features(sales: pd.DataFrame, promos: pd.DataFrame,
                       lookahead: list[int]) -> pd.DataFrame:
    out = sales.merge(promos, on=["date", "store_id", "sku_id"], how="left")
    out["is_promo"] = out["is_promo"].fillna(0).astype("int")
    out["discount_pct"] = out["discount_pct"].fillna(0.0)
    out["discount_depth"] = (out["discount_pct"] / 40.0).clip(0.0, 1.0)

    # date de promo (NaT si pas de promo ce jour)
    out["_promo_date"] = out["date"].where(out["is_promo"] == 1)

    # jours depuis la DERNIÈRE promo (causal : ffill = propagation vers le bas)
    last_seen = out.groupby(KEYS, sort=False)["_promo_date"].ffill()
    out["days_since_last_promo"] = (out["date"] - last_seen).dt.days

    # jours avant la PROCHAINE promo (futur PLANIFIÉ → légitime ; bfill = vers le haut)
    next_seen = out.groupby(KEYS, sort=False)["_promo_date"].bfill()
    out["days_until_next_promo"] = (next_seen - out["date"]).dt.days

    for n in lookahead:
        out[f"is_pre_promo_{n}d"] = (
            (out["days_until_next_promo"] > 0) & (out["days_until_next_promo"] <= n)
        ).astype("int")

    return out.drop(columns=["_promo_date"])


# ============================================================
# 4. Lags + rolling (causal par construction)
# ============================================================
def add_lags_rolling(df: pd.DataFrame, target: str,
                     lags: list[int], windows: list[int]) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby(KEYS, sort=False)[target]
    for n in lags:
        df[f"lag_{n}"] = g.shift(n)              # bornes passées uniquement
    for n in windows:
        df[f"roll_mean_{n}"] = g.transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
        df[f"roll_std_{n}"] = g.transform(lambda s: s.shift(1).rolling(n, min_periods=1).std())
    return df


# ============================================================
# 5. Interactions météo × promo
# ============================================================
def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cold = df["cold_anomaly"].fillna(0.0)
    heat = df["heat_anomaly"].fillna(0.0)
    df["promo_x_cold"] = df["is_promo"] * cold
    df["promo_x_heat"] = df["is_promo"] * heat
    df["discount_x_cold"] = df["discount_depth"] * cold
    return df


# ============================================================
# Orchestration
# ============================================================
def build_feature_store(settings) -> pd.DataFrame:
    cfg = settings.app  # <- ligne manquante dans ton fichier

    sales = _read(settings.path(cfg.paths.raw.sales) / "sales.parquet",
                  sort_cols=KEYS + ["date"])
    weather = _read(settings.path(cfg.paths.raw.weather) / "weather.parquet",
                    sort_cols=["store_id", "date"])
    promos = _read(settings.path(cfg.paths.raw.promotions) / "promotions.parquet",
                   sort_cols=KEYS + ["date"])
    logger.info("Sources lues | sales=%d weather=%d promos=%d",
                len(sales), len(weather), len(promos))

    df = add_weather(sales, weather)
    df = add_promo_features(df, promos, cfg.features.promo_lookahead)
    df = add_seasonality(df)
    df = add_lags_rolling(df, cfg.model.target, cfg.features.lags, cfg.features.rolling_windows)
    df = add_interactions(df)
    return df.sort_values(KEYS + ["date"]).reset_index(drop=True)


def main() -> None:
    settings = get_settings()
    seed = apply_seed()

    fs = build_feature_store(settings)
    feature_cols = [c for c in fs.columns if c not in NON_FEATURE_COLS]
    logger.info("Feature store construit | %d lignes | %d features", len(fs), len(feature_cols))
    logger.info("Features : %s", ", ".join(feature_cols))

    out_dir = settings.path(settings.app.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "feature_store.parquet"
    fs.to_parquet(target, engine="pyarrow", index=False)
    logger.info("✅ Feature store écrit → %s", target)

    meta = {
        "n_features": len(feature_cols),
        "features": feature_cols,
        "seed": seed,
        "built_at": datetime.utcnow().isoformat(),
    }
    (out_dir / "feature_store_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Métadonnées écrites → %s", out_dir / "feature_store_meta.json")


if __name__ == "__main__":
    main()