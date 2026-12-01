"""
YuleCast — Features de retard (lags).

Principe : une prévision de demande est AUTOCORRÉLATIVE. La vente d'hier,
d'il y a 7 jours (même jour de semaine) et d'il y a 365 jours (même jour de
l'an dernier) sont les 3 meilleurs prédicteurs d'une série retail.

ANTI-FUITE (garanti par construction) :
    lag(col, n) retourne la valeur du jour J-n. La borne est TOUJOURS dans
    le passé. Il est structurellement impossible qu'un lag regarde le futur.
    Les n premières lignes de chaque série (par grain) sont NULL : normal,
    on n'a pas d'historique avant le début de la série.

Grain de partitionnement = (store_id, sku_id) : chaque série temporelle est
une combinaison magasin × référence. C'est l'unité de prévision.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def add_lags(
    df: DataFrame,
    target: str = "units_sold",
    lags: list[int] | None = None,
    keys: tuple[str, ...] = ("store_id", "sku_id"),
) -> DataFrame:
    """
    Ajoute une colonne `lag_{n}` par retard n demandé.

    Args:
        df     : DataFrame au grain (date, store_id, sku_id), triable par date.
        target : colonne cible à retarder (défaut : units_sold).
        lags   : retards en jours (défaut : [1, 7, 14, 28, 365]).
        keys   : colonnes définissant la série temporelle.
    """
    if lags is None:
        lags = [1, 7, 14, 28, 365]

    # Fenêtre : partition = série, ordre = chronologique.
    # lag() lit strictement en AMONT de la ligne courante → causal.
    window = Window.partitionBy(*keys).orderBy("date")

    out = df
    for n in lags:
        out = out.withColumn(f"lag_{n}", F.lag(F.col(target), n).over(window))
    return out