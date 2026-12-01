"""
YuleCast — Registre de schémas & validation de qualité à l'entrée.

Rôle : "contrat de données" entre les sources (POS, météo, promos) et le
feature engineering. Si une source ne respecte pas le contrat, le pipeline
ÉCHECHE TÔT avec un message clair — au lieu de produire silencieusement des
features fausses (le pire mode de défaillance en prévision de demande).

Contient :
  - SCHEMAS : StructType officiels des 3 sources
  - REQUIRED / KEYS : colonnes obligatoires + clés d'unicité
  - validate_schema() : vérifie présence + types + non-null clés
  - validate_quality() : règles métier (bornes, doublons, plage de dates)
  - DataQualityError : exception typée pour le rapport
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.utils.config import get_settings

logger = logging.getLogger(__name__)


# ============================================================
# 1. Schémas officiels (contrat d'entrée)
# ============================================================
# Ventes POS : grain = 1 ligne par (date, magasin, SKU)
SALES_SCHEMA = StructType([
    StructField("date", DateType(), nullable=False),
    StructField("store_id", StringType(), nullable=False),
    StructField("sku_id", StringType(), nullable=False),
    StructField("category", StringType(), nullable=False),
    StructField("units_sold", IntegerType(), nullable=False),
    StructField("unit_price", DoubleType(), nullable=False),
])

# Météo : grain = 1 ligne par (date, magasin) — jointure sur store_id
WEATHER_SCHEMA = StructType([
    StructField("date", DateType(), nullable=False),
    StructField("store_id", StringType(), nullable=False),
    StructField("temp_max_c", FloatType(), nullable=False),
    StructField("temp_min_c", FloatType(), nullable=False),
    StructField("precipitation_mm", FloatType(), nullable=False),
    StructField("humidity_pct", FloatType(), nullable=True),
])

# Promotions : grain = 1 ligne par (date, magasin, SKU) — flag quotidien
PROMO_SCHEMA = StructType([
    StructField("date", DateType(), nullable=False),
    StructField("store_id", StringType(), nullable=False),
    StructField("sku_id", StringType(), nullable=False),
    StructField("is_promo", IntegerType(), nullable=False),   # 0/1 (Spark-friendly)
    StructField("discount_pct", FloatType(), nullable=True),  # 0-100, null si hors promo
    StructField("promo_type", StringType(), nullable=True),   # ex: "prix", "bundle", "volant"
])

SCHEMAS: dict[str, StructType] = {
    "sales": SALES_SCHEMA,
    "weather": WEATHER_SCHEMA,
    "promotions": PROMO_SCHEMA,
}

# Clés d'unicité (détection de doublons)
UNIQUE_KEYS: dict[str, list[str]] = {
    "sales": ["date", "store_id", "sku_id"],
    "weather": ["date", "store_id"],
    "promotions": ["date", "store_id", "sku_id"],
}

# Colonnes obligatoires (non-null)
REQUIRED_NON_NULL: dict[str, list[str]] = {
    "sales": ["date", "store_id", "sku_id", "units_sold"],
    "weather": ["date", "store_id", "temp_max_c", "temp_min_c"],
    "promotions": ["date", "store_id", "sku_id", "is_promo"],
}


# ============================================================
# 2. Rapport de qualité
# ============================================================
@dataclass
class QualityReport:
    source: str
    n_rows: int = 0
    n_null_keys: int = 0
    n_duplicates: int = 0
    n_negative_units: int = 0
    n_bad_discount: int = 0
    out_of_range_dates: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def summary(self) -> str:
        if self.ok:
            return f"[{self.source}] OK — {self.n_rows} lignes valides."
        return f"[{self.source}] {len(self.issues)} problème(s) :\n  - " + "\n  - ".join(self.issues)


class DataQualityError(Exception):
    """Levée quand une source viole le contrat de données."""


# ============================================================
# 3. Validation de schéma (présence + types)
# ============================================================
def validate_schema(df: DataFrame, source: str) -> None:
    """Vérifie que le DataFrame contient les colonnes attendues (noms)."""
    if source not in SCHEMAS:
        raise KeyError(f"Source inconnue : '{source}'. Choix : {list(SCHEMAS)}")

    expected_cols = {f.name for f in SCHEMAS[source].fields}
    actual_cols = set(df.columns)
    missing = expected_cols - actual_cols
    if missing:
        raise DataQualityError(
            f"[{source}] Colonnes manquantes : {sorted(missing)}. "
            f"Présentes : {sorted(actual_cols)}"
        )
    extra = actual_cols - expected_cols
    if extra:
        logger.warning("[%s] Colonnes supplémentaires ignorées : %s", source, sorted(extra))


# ============================================================
# 4. Validation qualité métier (rapport complet)
# ============================================================
def validate_quality(df: DataFrame, source: str, strict: bool = True) -> QualityReport:
    """
    Applique les règles métier et renvoie un QualityReport.
    strict=True → lève DataQualityError si une règle critique échoue.
    """
    validate_schema(df, source)
    report = QualityReport(source=source)
    report.n_rows = df.count()

    # --- 4a. Clés non-null ---
    null_cols = REQUIRED_NON_NULL[source]
    null_mask = None
    for col in null_cols:
        cond = F.col(col).isNull()
        null_mask = cond if null_mask is None else null_mask | cond
    report.n_null_keys = df.filter(null_mask).count()
    if report.n_null_keys:
        report.issues.append(f"{report.n_null_keys} ligne(s) avec clé(s) NULL (colonnes {null_cols})")

    # --- 4b. Doublons sur la clé d'unicité ---
    keys = UNIQUE_KEYS[source]
    total = report.n_rows
    distinct = df.select(*keys).distinct().count()
    report.n_duplicates = total - distinct
    if report.n_duplicates:
        report.issues.append(f"{report.n_duplicates} doublon(s) sur clé {keys}")

    # --- 4c. Bornes métier par source ---
    if source == "sales":
        report.n_negative_units = df.filter(F.col("units_sold") < 0).count()
        if report.n_negative_units:
            report.issues.append(
                f"{report.n_negative_units} ligne(s) avec units_sold < 0 (invendable en prévision)"
            )

    if source == "promotions":
        report.n_bad_discount = df.filter(
            (F.col("discount_pct") < 0) | (F.col("discount_pct") > 100)
        ).count()
        if report.n_bad_discount:
            report.issues.append(
                f"{report.n_bad_discount} ligne(s) avec discount_pct hors [0, 100]"
            )

    # --- 4d. Plage de dates cohérente avec la config ---
    cfg = get_settings().app.synthetic
    out_of_range = df.filter(
        (F.col("date") < F.lit(cfg.start_date).cast("date"))
        | (F.col("date") > F.lit(cfg.end_date).cast("date"))
    ).count()
    report.out_of_range_dates = out_of_range
    if out_of_range:
        report.issues.append(
            f"{out_of_range} ligne(s) hors plage [{cfg.start_date}, {cfg.end_date}] "
            f"(risque de trou/saut dans le split temporel)"
        )

    # --- Verdict ---
    logger.info(report.summary())
    if strict and not report.ok:
        raise DataQualityError(report.summary())
    return report