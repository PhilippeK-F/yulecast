"""
YuleCast — Moyennes glissantes (rolling means) + dispersion.

Rôle business : lisser le bruit quotidien pour dégager le NIVEAU de demande
récent. Un retailer raisonne en "ventes moyennes des 7/30 derniers jours"
pour dimensionner son réassort, pas sur le chiffre sec du jour J.

ANTI-FUITE (garanti par construction) :
    rowsBetween(-n+1, 0) → la fenêtre couvre le jour J et les (n-1) jours
    AVANT. La borne haute est 0 (jamais positive) → jamais de futur.
    Une moyenne glissante "centrée" (bornes -k/+k) serait une FUITE : on ne
    la fait pas.

NOTE CONTIGUÏTÉ : rowsBetween compte des LIGNES, pas des jours calendaires.
Ici le dataset a 1 ligne/jour/SKU sans trou → lignes == jours, c'est exact.
Si un jour peut manquer (fermeture magasin), passer en `rangeBetween` sur une
colonne date-epoch (voir `add_rolling_safe`, plus bas) pour rester correct.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def add_rolling(
    df: DataFrame,
    target: str = "units_sold",
    windows: list[int] | None = None,
    keys: tuple[str, ...] = ("store_id", "sku_id"),
) -> DataFrame:
    """
    Ajoute par fenêtre n :
        - `roll_mean_{n}` : moyenne mobile sur n jours (causale)
        - `roll_std_{n}`  : écart-type (proxy de volatilité → aide l'intervalle
                            de confiance en aval)
    """
    if windows is None:
        windows = [7, 14, 30, 90]

    out = df
    for n in windows:
        # Fenêtre CAUSALE : du jour J-(n-1) au jour J inclus.
        win = (
            Window.partitionBy(*keys)
            .orderBy("date")
            .rowsBetween(-(n - 1), 0)
        )
        out = out.withColumn(f"roll_mean_{n}", F.avg(F.col(target)).over(win))
        out = out.withColumn(f"roll_std_{n}", F.stddev(F.col(target)).over(win))
    return out


def add_rolling_safe(
    df: DataFrame,
    target: str = "units_sold",
    windows: list[int] | None = None,
    keys: tuple[str, ...] = ("store_id", "sku_id"),
) -> DataFrame:
    """
    Variante robuste aux TROUS de dates : fenêtre en JOURS CALENDAIRES via
    rangeBetween sur un epoch (nb de jours), pas rowsBetween (nb de lignes).
    À préférer dès qu'un SKU peut avoir des jours manquants (magasin fermé,
    rupture) — sinon rowsBetween sous-estimerait la fenêtre réelle.
    """
    if windows is None:
        windows = [7, 14, 30, 90]

    # epoch en jours : date → nb de jours depuis 1970 (entier)
    out = df.withColumn(
        "_date_epoch_days", F.datediff(F.col("date"), F.lit("1970-01-01"))
    )
    for n in windows:
        win = (
            Window.partitionBy(*keys)
            .orderBy("_date_epoch_days")
            .rangeBetween(-(n - 1), 0)  # bornes en JOURS, pas en lignes
        )
        out = out.withColumn(f"roll_mean_{n}", F.avg(F.col(target)).over(win))
        out = out.withColumn(f"roll_std_{n}", F.stddev(F.col(target)).over(win))
    return out.drop("_date_epoch_days")