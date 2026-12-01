"""
YuleCast — Features de saisonnalité & calendrier.

Deux familles :
  1. Features temporelles CATÉGORIELLES (mois, jour de semaine, trimestre…)
     → le modèle apprend "décembre ≠ mars" par one-hot / target encoding.
  2. Features CYCLIQUES sin/cos → résolvent la discontinuité artificielle des
     entiers. Encodé en 1..12, décembre (12) et janvier (1) sont numériquement
     loin alors qu'ils sont temporellement voisins. La projection sur un cercle
     (sin/cos) rend "27 déc" et "2 jan" proches — indispensable pour capter le
     pic de Noël qui chevauche la frontière d'année.

ANTI-FUITE : toutes ces features ne dépendent QUE de la date du jour (jamais
de la cible units_sold). Elles sont donc calculables en INFERENCE pour un jour
futur sans rien "regarder" → zéro fuite par construction.

Feature métier Noël : `days_to_christmas` encode la distance au 25 décembre,
le cœur de la saisonnalité du projet (spécial fêtes).
"""

from __future__ import annotations

import math

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def _cyclic(col, period: float) -> tuple:
    """Retourne (sin, cos) d'une position cyclique normalisée sur [0, 2π)."""
    angle = 2 * math.pi * (col.cast("double") / period)
    return F.sin(angle), F.cos(angle)


def add_seasonality(
    df: DataFrame,
    holiday_country: str = "FR",
    date_col: str = "date",
) -> DataFrame:
    """
    Ajoute le bloc saisonnier complet.
    `holiday_country` est gardé en signature pour l'extension jours fériés
    (voir holiday_features.py) ; ici on reste sur le calendrier générique.
    """
    out = df

    # --- 1. Features catégorielles brutes (le modèle les traitera en cat) ---
    out = out.withColumn("day_of_week", F.dayofweek(date_col) - 1)   # 0=lundi
    out = out.withColumn("day_of_month", F.dayofmonth(date_col))
    out = out.withColumn("month", F.month(date_col))
    out = out.withColumn("quarter", F.quarter(date_col))
    out = out.withColumn("week_of_year", F.weekofyear(date_col))
    out = out.withColumn("day_of_year", F.dayofyear(date_col))

    # --- 2. Flag week-end (signal retail fort : magasin physique) ---
    out = out.withColumn("is_weekend", (F.col("day_of_week") >= 5).cast("int"))

    # --- 3. Encodage cyclique (sin/cos) — anti-discontinuité ---
    for src, period in [
        ("month", 12.0),
        ("day_of_week", 7.0),
        ("day_of_year", 365.25),   # tolère l'année bissextile
        ("week_of_year", 52.18),
    ]:
        s, c = _cyclic(F.col(src), period)
        out = out.withColumn(f"{src}_sin", s).withColumn(f"{src}_cos", c)

    # --- 4. Feature métier : distance au 25 décembre (cœur du sujet Noël) ---
    # 25 déc de l'année courante
    xmas = F.to_date(F.concat(F.year(date_col), F.lit("-12-25")))
    diff = F.datediff(xmas, date_col)  # >0 avant Noël, <0 après
    # distance CYCLIQUE : on veut le Noël le plus proche (avant OU après)
    out = out.withColumn(
        "days_to_christmas",
        F.when(diff <= 0, F.least(diff.abs(), 365 - diff.abs()))
         .otherwise(F.least(diff, 365 - diff)),
    )
    # pic de Noël binaire (fenêtre 1-24 déc) — signal marketing direct
    out = out.withColumn(
        "is_christmas_season",
        ((F.col("month") == 12) & (F.col("day_of_month") <= 24)).cast("int"),
    )
    return out