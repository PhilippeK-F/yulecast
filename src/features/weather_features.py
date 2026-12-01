"""
YuleCast — Features météo.

Le signal météo utile n'est PAS la température brute (corrélée à la saison :
il fait froid en décembre, qui est déjà notre pic → redondance/confusion).
Le signal exploitable est l'ÉCART À LA NORMALE : un 5°C en mai (anormalement
froid) booste le chocolat chaud, un 5°C en janvier ne dit rien d'exceptionnel.

Grain : la météo arrive au grain (date, store_id) et se propage à TOUS les SKU
d'un magasin via la jointure. C'est cohérent : il fait le même temps pour tous
les rayons d'un même magasin.

ANTI-FUITE : pour un horizon court (<= 30 j), la météo du jour J est soit
OBSERVÉE (J passé), soit disponible via un BULLETIN (J+1..J+3 fiable, au-delà
dégradé). En production, on alimente ces features avec les prévisions météo
officielles, pas avec le réel. La feature est calculable en inference, donc
pas de fuite — mais sa PRÉCISION décroît avec l'horizon.

Feature métier : interaction temp×promo — une promo boisson chaude par grand
froid vend davantage qu'à température normale (effet multiplicatif).
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def add_weather(
    sales: DataFrame,
    weather: DataFrame,
    keys: tuple[str, ...] = ("date", "store_id"),
) -> DataFrame:
    """
    Joint la météo au grain (date, store_id) et calcule les features dérivées.
    LEFT join : un jour sans relevé météo reste présent (features null).
    """
    wx = weather.select(
        *keys,
        F.col("temp_max_c"),
        F.col("temp_min_c"),
        F.col("precipitation_mm"),
        F.col("humidity_pct"),
    )
    out = sales.join(wx, on=list(keys), how="left")

    # amplitude thermique (jour/nuit) : proxy de saison + confort
    out = out.withColumn("temp_amplitude", F.col("temp_max_c") - F.col("temp_min_c"))
    out = out.withColumn("temp_mean", (F.col("temp_max_c") + F.col("temp_min_c")) / 2.0)

    # pluie : flag + intensité (baisse trafic magasin physique)
    out = out.withColumn("is_rainy", (F.col("precipitation_mm") > 1.0).cast("int"))

    # --- ÉCART À LA NORMALE SAISONNIÈRE (le vrai signal) ---
    # normale théorique par jour de l'année (cycle sinusoïdal, même forme que
    # le générateur) → on la recalcule côté features, pas stockée en dur.
    doy = F.dayofyear("date").cast("double")
    normal_max = 12.5 + 9.5 * F.sin(2 * F.pi() * (doy - 105.0) / 365.0)  # FIX : F.pi()
    out = out.withColumn("temp_dev_from_normal", F.col("temp_max_c") - normal_max)
    # froid anormal (positif = plus froid que la normale) → moteur boissons chaudes
    out = out.withColumn("cold_anomaly", F.greatest(F.lit(0.0), -F.col("temp_dev_from_normal")))
    # chaleur anormale → moteur boissons fraîches/glaces
    out = out.withColumn("heat_anomaly", F.greatest(F.lit(0.0), F.col("temp_dev_from_normal")))

    return out


def add_weather_interactions(
    df: DataFrame,
    promo_col: str = "is_promo",
) -> DataFrame:
    """
    Interactions météo × promo : capte l'effet MULTIPLICATIF (une promo par
    grand froid amplifie la demande au-delà de la somme des deux effets seuls).
    À appeler APRÈS add_promo_features (nécessite is_promo/discount_depth).
    """
    out = df
    if promo_col in out.columns:
        promo = F.col(promo_col)
        out = out.withColumn("promo_x_cold", promo * F.coalesce(F.col("cold_anomaly"), F.lit(0.0)))
        out = out.withColumn("promo_x_heat", promo * F.coalesce(F.col("heat_anomaly"), F.lit(0.0)))
        if "discount_depth" in out.columns:
            out = out.withColumn(
                "discount_x_cold", F.col("discount_depth") * F.coalesce(F.col("cold_anomaly"), F.lit(0.0))
            )
    return out