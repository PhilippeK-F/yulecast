"""
YuleCast — Générateur de données synthétiques réalistes (orientation Noël).

Produit 3 datasets conformes aux schémas de src/ingestion/schema_registry.py :
    - ventes POS   (date, store_id, sku_id, category, units_sold, unit_price)
    - météo        (date, store_id, temp_max_c, temp_min_c, precipitation_mm, humidity_pct)
    - promotions   (date, store_id, sku_id, is_promo, discount_pct, promo_type)

Modèle de demande (génératif, pas de fuite) :
    units = base
            × trend(croissance annuelle)
            × seasonality(Noël + Pâques + hebdo)
            × promo_uplift(1.3–2.2)  × stockpilage(-1 avant promo)
            × weather_effect(catégorie × froid/chaleur)
            × Poisson(bruit)

NOTE moteur : l'écriture se fait en Parquet NATIF (pandas + pyarrow), pas via
Spark. Spark n'apporte rien à la génération de données mock et son écriture
Parquet sur Windows exige Hadoop/winutils. Spark intervient à l'étape
suivante (feature engineering), où il est indispensable.

Reproductibilité : seed maître via utils.config.apply_seed().
Le grain (date, store, sku) est unique par construction → aucun doublon.

Usage :
    python scripts/generate_synthetic_data.py
    python scripts/generate_synthetic_data.py --n-skus 80 --n-stores 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

# Bootstrap : rend `src` et `config` importables quand le projet n'est pas
# installé en mode éditable (robuste même si `pip install -e .` manque).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.utils.config import apply_seed, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("yulecast.synthetic")


# ============================================================
# 1. Catalogue produits (catégories retail parlantes)
# ============================================================
# weather_beta : sensibilité de la demande au FROID (température sous la normale).
#   >0  → vend plus quand il fait froid (chocolat chaud, vin chaud, déco hiver)
#   <0  → vend plus quand il fait chaud (sodas, glaces)
#   ~0  → insensible (papier cadeau, jouets)
CATALOG = [
    # category,        base_units, unit_price, weather_beta, christmas_beta
    ("chocolat_chaud",   120, 3.20,  0.9, 0.6),
    ("vin_chaud",         80, 5.50,  1.1, 0.8),
    ("deco_noel",         60, 9.90,  0.3, 1.4),
    ("jouets",           100, 24.0,  0.0, 1.6),
    ("epicerie_fine",     70, 12.0,  0.2, 1.0),
    ("cafe_grains",       90, 8.50,  0.5, 0.4),
    ("sodas",            150, 1.80, -0.8, 0.0),
    ("glaces",            90, 4.20, -1.0, 0.0),
    ("papier_cadeau",     80, 2.50,  0.0, 1.3),
    ("bougies",           65, 6.00,  0.4, 0.9),
]

PROMO_TYPES = ["prix", "bundle", "volant", "fidelite"]


# ============================================================
# 2. Fonctions saisonnières
# ============================================================
def seasonality_factor(month: int, day: int, christmas_beta: float) -> float:
    """Multiplicateur saisonnier : pic Nov-Déc (Noël) + léger rebond Pâques."""
    # Pic de Noël : monte progressivement dès nov, culmine autour du 20 déc
    if month == 11:
        xmas = 1.3
    elif month == 12:
        # pic fin de mois, retombe après le 26 (retours)
        xmas = 2.0 if day <= 24 else 1.1
    elif month == 1:
        xmas = 0.7  # creux post-fêtes
    else:
        xmas = 1.0
    # Pâques (avril) : léger rebond épicerie fine / chocolat
    easter = 1.2 if month == 4 else 1.0
    # pondère par la sensibilité Noël de la catégorie
    xmas = 1.0 + (xmas - 1.0) * christmas_beta
    return xmas * easter


def weekday_factor(weekday: int) -> float:
    """Sam/dim > semaine (magasin physique)."""
    return 1.35 if weekday >= 5 else 1.0


def weather_effect(temp_max_c: float, beta: float, normal_temp: float) -> float:
    """
    Effet météo centré sur la normale saisonnière.
    beta>0 : le froid (temp < normale) booste la demande.
    """
    deviation = normal_temp - temp_max_c  # >0 si plus froid que la normale
    effect = 1.0 + beta * 0.02 * deviation  # pente douce, bornée
    return float(np.clip(effect, 0.6, 1.6))


# ============================================================
# 3. Générateur météo (cohérent, saisonnier, par magasin)
# ============================================================
def generate_weather(dates: pd.DatetimeIndex, stores: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Météo réaliste : cycle annuel + bruit AR(1) (persistance jour à jour)."""
    rows = []
    for store_idx, store in enumerate(stores):
        # léger décalage de climat par magasin (nord/sud)
        climate_shift = (store_idx - len(stores) / 2) * 1.5
        prev_temp = 8.0
        for d in dates:
            doy = d.day_of_year  # CORRECTIF : dayofyear → day_of_year (pandas 2.x+)
            # normale saisonnière : ~3°C en janvier, ~22°C en juillet
            normal_max = 12.5 + 9.5 * np.sin(2 * np.pi * (doy - 105) / 365)
            normal_max += climate_shift
            # AR(1) : la météo d'aujourd'hui dépend d'hier (persistance réaliste)
            temp_max = 0.7 * prev_temp + 0.3 * normal_max + rng.normal(0, 2.5)
            temp_min = temp_max - rng.uniform(3, 9)
            prev_temp = temp_max
            precip = max(0.0, rng.gamma(shape=0.6, scale=3.0) - 0.8)
            humidity = float(np.clip(rng.normal(75, 12), 30, 100))
            rows.append((d.date(), store, round(temp_max, 1), round(temp_min, 1),
                         round(precip, 1), round(humidity, 1)))
    return pd.DataFrame(rows, columns=[
        "date", "store_id", "temp_max_c", "temp_min_c",
        "precipitation_mm", "humidity_pct",
    ])


# ============================================================
# 4. Générateur promotions (calendrier marketing réaliste)
# ============================================================
def generate_promotions(
    dates: pd.DatetimeIndex, stores: list[str], skus: pd.DataFrame,
    cfg, rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Fenêtres promo réalistes : Black Friday (fin nov), Noël (déc),
    soldes (jan & juil), + promos ponctuelles aléatoires.
    """
    def in_black_friday(d: date) -> bool:
        return d.month == 11 and 22 <= d.day <= 30

    def in_december(d: date) -> bool:
        return d.month == 12 and 1 <= d.day <= 23

    def in_sales(d: date) -> bool:
        return (d.month == 1 and 8 <= d.day <= 31) or (d.month == 7 and 1 <= d.day <= 20)

    rows = []
    for _, sku_row in skus.iterrows():
        for store in stores:
            for d in dates:
                is_promo = 0
                promo_type = None
                discount = None
                if in_black_friday(d) or in_december(d):
                    if rng.random() < 0.45:
                        is_promo = 1
                        promo_type = rng.choice(PROMO_TYPES)
                        discount = round(rng.uniform(10, 40), 1)
                elif in_sales(d):
                    if rng.random() < 0.30:
                        is_promo = 1
                        promo_type = "prix"
                        discount = round(rng.uniform(20, 50), 1)
                elif rng.random() < 0.04:
                    is_promo = 1
                    promo_type = rng.choice(PROMO_TYPES)
                    discount = round(rng.uniform(5, 25), 1)
                rows.append((d.date(), store, sku_row["sku_id"], is_promo, discount, promo_type))
    return pd.DataFrame(rows, columns=[
        "date", "store_id", "sku_id", "is_promo", "discount_pct", "promo_type",
    ])


# ============================================================
# 5. Générateur ventes (le cœur : saisonnalité × promo × météo)
# ============================================================
def generate_sales(
    dates: pd.DatetimeIndex, stores: list[str], skus: pd.DataFrame,
    weather: pd.DataFrame, promos: pd.DataFrame, cfg, rng: np.random.Generator,
) -> pd.DataFrame:
    """Demande générative avec interaction promo × météo × saison."""
    wx = weather.set_index(["date", "store_id"])["temp_max_c"]
    promo_lookup = promos.set_index(["date", "store_id", "sku_id"])[["is_promo", "discount_pct"]]

    start = dates[0]
    rows = []
    for _, sku_row in skus.iterrows():
        sku = sku_row["sku_id"]
        cat = sku_row["category"]
        base = sku_row["base_units"]
        price = sku_row["unit_price"]
        w_beta = sku_row["weather_beta"]
        x_beta = sku_row["christmas_beta"]

        for store in stores:
            for i, d in enumerate(dates):
                # trend de croissance annuel (~6 %/an)
                years = (d - start).days / 365.25
                trend = 1.0 + 0.06 * years

                # saisonnalité + jour de semaine
                season = seasonality_factor(d.month, d.day, x_beta)
                weekday = weekday_factor(d.weekday())

                # promo : uplift proportionnel au discount + effet de stockpilage
                promo_key = (d.date(), store, sku)
                if promo_key in promo_lookup.index:
                    is_promo, discount = promo_lookup.loc[promo_key]
                else:
                    is_promo, discount = 0, 0.0

                if is_promo == 1:
                    depth = (discount or 0) / 40.0
                    promo_factor = cfg.promo_uplift_min + depth * (cfg.promo_uplift_max - cfg.promo_uplift_min)
                else:
                    promo_factor = 1.0
                    # stockpilage : le jour AVANT une promo, la demande baisse
                    if i + 1 < len(dates):
                        nxt = (dates[i + 1].date(), store, sku)
                        if nxt in promo_lookup.index and promo_lookup.loc[nxt, "is_promo"] == 1:
                            promo_factor = 0.85

                # météo
                temp_max = wx.loc[(d.date(), store)]
                normal = 12.5 + 9.5 * np.sin(2 * np.pi * (d.day_of_year - 105) / 365)  # CORRECTIF
                wx_factor = weather_effect(temp_max, w_beta, normal)

                # demande attendue + bruit Poisson (counts entiers, variance = moyenne)
                lam = base * trend * season * weekday * promo_factor * wx_factor
                lam = max(lam, 0.5)
                units = rng.poisson(lam * (1 + rng.normal(0, cfg.noise_std)))
                units = max(int(units), 0)

                rows.append((d.date(), store, sku, cat, units, price))

    return pd.DataFrame(rows, columns=[
        "date", "store_id", "sku_id", "category", "units_sold", "unit_price",
    ])


# ============================================================
# 6. Normalisation dtypes (contrat schema_registry.py)
# ============================================================
def normalize_dtypes(sales: pd.DataFrame, weather: pd.DataFrame, promos: pd.DataFrame) -> None:
    """Force les dtypes pour coller au contrat d'entrée (in-place)."""
    sales["date"] = pd.to_datetime(sales["date"]).dt.date
    sales["store_id"] = sales["store_id"].astype("string")
    sales["sku_id"] = sales["sku_id"].astype("string")
    sales["category"] = sales["category"].astype("string")
    sales["units_sold"] = sales["units_sold"].astype("int32")
    sales["unit_price"] = sales["unit_price"].astype("float64")

    weather["date"] = pd.to_datetime(weather["date"]).dt.date
    weather["store_id"] = weather["store_id"].astype("string")
    for c in ["temp_max_c", "temp_min_c", "precipitation_mm", "humidity_pct"]:
        weather[c] = weather[c].astype("float32")

    promos["date"] = pd.to_datetime(promos["date"]).dt.date
    promos["store_id"] = promos["store_id"].astype("string")
    promos["sku_id"] = promos["sku_id"].astype("string")
    promos["is_promo"] = promos["is_promo"].astype("int32")
    promos["discount_pct"] = promos["discount_pct"].astype("float32")
    promos["promo_type"] = promos["promo_type"].astype("string")


# ============================================================
# 7. Orchestration + écriture Parquet (pyarrow natif)
# ============================================================
def main(n_skus: int | None, n_stores: int | None) -> None:
    settings = get_settings()
    cfg = settings.app.synthetic
    seed = apply_seed()
    rng = np.random.default_rng(seed)
    logger.info("Seed maître = %d | n_skus=%d n_stores=%d",
                seed, n_skus or cfg.n_skus, n_stores or cfg.n_stores)

    n_skus = n_skus or cfg.n_skus
    n_stores = n_stores or cfg.n_stores

    # calendrier complet (1 ligne / jour)
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D")
    stores = [f"STORE_{i+1:02d}" for i in range(n_stores)]

    # catalogue SKU (répète les catégories pour atteindre n_skus)
    catalog_rows = []
    for i in range(n_skus):
        cat = CATALOG[i % len(CATALOG)]
        catalog_rows.append({
            "sku_id": f"SKU_{i+1:04d}",
            "category": cat[0],
            "base_units": cat[1],
            "unit_price": cat[2],
            "weather_beta": cat[3],
            "christmas_beta": cat[4],
        })
    skus = pd.DataFrame(catalog_rows)

    # génération
    logger.info("Génération météo...")
    weather = generate_weather(dates, stores, rng)
    logger.info("Génération promotions...")
    promos = generate_promotions(dates, stores, skus, cfg, rng)
    logger.info("Génération ventes (le plus coûteux)...")
    sales = generate_sales(dates, stores, skus, weather, promos, cfg, rng)

    # normalisation + écriture Parquet NATIVE (pyarrow, zéro Spark/Hadoop)
    normalize_dtypes(sales, weather, promos)
    outputs = {
        "sales": (sales, settings.app.paths.raw.sales),
        "weather": (weather, settings.app.paths.raw.weather),
        "promotions": (promos, settings.app.paths.raw.promotions),
    }
    for source, (df, rel_path) in outputs.items():
        out_dir = settings.path(rel_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"{source}.parquet"
        df.to_parquet(target, engine="pyarrow", index=False)
        logger.info("Écrit %s (%d lignes) → %s", source, df.shape[0], target)

    logger.info("✅ Données synthétiques générées dans data/raw/ (écriture pyarrow native)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Génère les données synthétiques YuleCast")
    parser.add_argument("--n-skus", type=int, default=None, help="Nombre de références (override config)")
    parser.add_argument("--n-stores", type=int, default=None, help="Nombre de magasins (override config)")
    args = parser.parse_args()
    main(args.n_skus, args.n_stores)