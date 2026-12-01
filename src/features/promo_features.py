"""
YuleCast — Features promotion.

Le flag promo binaire seul est INSUFFISANT. Un modèle performant a besoin de
démêler trois effets business distincts :

  1. EFFET CONTEMPORAIN : le jour de la promo, la demande est boostée
     (is_promo + discount_pct → élasticité prix).
  2. EFFET DE STOCKPILAGE (pull-forward) : les jours AVANT une promo, la
     demande BAISSE (les clients attendent). Sans cette feature, le modèle
     sur-prédit systématiquement le lendemain d'une promo.
  3. EFFET DE REPORT (push-back) : les jours APRÈS une promo, la demande
     retombe sous la normale (stock déjà fait).

ANTI-FUITE — point CRITIQUE :
    `days_since_last_promo` et `days_until_next_promo` regardent dans le FUTUR
    (le prochain événement promo). Ce n'est PAS une fuite ICI, car le
    calendrier promo est un DONNÉE PLANIFIÉE, connue à l'avance (le marketing
    décide des promos bien avant). C'est la distinction fondamentale :
      - une feature météo/cible qui regarde J+1 = FUITE (inconnu en prod)
      - une feature promo qui regarde J+1 = LÉGITIME (plan marketing connu)
    On documente explicitement cette nuance : c'est ce qui distingue un
    pipeline correct d'un pipeline qui triche sans le savoir.

Jointure : le flag promo arrive au grain (date, store, sku). On le joint à la
table de ventes sur ces 3 clés.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def join_promo(
    sales: DataFrame,
    promos: DataFrame,
    keys: tuple[str, ...] = ("date", "store_id", "sku_id"),
) -> DataFrame:
    """
    Joint le flag promo à la table de ventes (LEFT join : un jour sans promo
    reste présent avec is_promo=0). Remplit les null de discount_pct à 0.
    """
    promo_cols = promos.select(
        *keys,
        F.col("is_promo"),
        F.coalesce(F.col("discount_pct"), F.lit(0.0)).alias("discount_pct"),
        F.coalesce(F.col("promo_type"), F.lit("none")).alias("promo_type"),
    )
    out = sales.join(promo_cols, on=list(keys), how="left")
    out = out.withColumn("is_promo", F.coalesce(F.col("is_promo"), F.lit(0)))
    out = out.withColumn("discount_pct", F.coalesce(F.col("discount_pct"), F.lit(0.0)))
    return out


def add_promo_features(
    df: DataFrame,
    lookahead: list[int] | None = None,
    keys: tuple[str, ...] = ("store_id", "sku_id"),
) -> DataFrame:
    """
    Construit le bloc promo complet à partir d'une table déjà jointe contenant
    `is_promo` et `discount_pct`.
    """
    if lookahead is None:
        lookahead = [7, 14]

    win = Window.partitionBy(*keys).orderBy("date")
    out = df

    # --- 1. Effet contemporain : profondeur du discount ---
    # normalisé 0..1 (40% = discount max réaliste) → élasticité lisible
    out = out.withColumn("discount_depth", (F.col("discount_pct") / 40.0).clip(0.0, 1.0))

    # --- 2. Jours depuis la DERNIÈRE promo (effet de report / post-promo) ---
    # date de la dernière promo passée (lag sur les dates où is_promo=1)
    last_promo_date = F.when(F.col("is_promo") == 1, F.col("date"))
    last_seen = F.max(last_promo_date).over(win.rowsBetween(Window.unboundedPreceding, 0))
    out = out.withColumn(
        "days_since_last_promo",
        F.datediff(F.col("date"), last_seen),
    )

    # --- 3. Jours AVANT la prochaine promo (effet de stockpilage) ---
    # window ASC → le prochain événement promo est en AVANT (bornes positives)
    win_asc = Window.partitionBy(*keys).orderBy("date").rowsBetween(0, Window.unboundedPreceding)
    next_promo_date = F.when(F.col("is_promo") == 1, F.col("date"))
    next_seen = F.min(next_promo_date).over(win_asc)
    out = out.withColumn(
        "days_until_next_promo",
        F.datediff(next_seen, F.col("date")),
    )

    # --- 4. Flag "proche d'une promo" (fenêtre de stockpilage) ---
    # le jour J est dans la fenêtre de stockpilage si une promo arrive sous N j
    for n in lookahead:
        out = out.withColumn(
            f"is_pre_promo_{n}d",
            ((F.col("days_until_next_promo") > 0)
             & (F.col("days_until_next_promo") <= n)).cast("int"),
        )

    # --- 5. Promo encodée en catégorielle (type de mécanique promo) ---
    out = out.withColumn("promo_type", F.col("promo_type"))

    return out