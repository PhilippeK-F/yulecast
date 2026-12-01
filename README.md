# 🎄 YuleCast

> **Prévision de demande retail orientée Noël** : Spark · LightGBM · MLflow · FastAPI · PostgreSQL

![PySpark](https://img.shields.io/badge/PySpark-E25A1C?logo=apachespark&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02A84F)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)

---

## Le problème business

Un retailer doit commander ses références de Noël des semaines à l'avance. Trop peu : rupture de stock en pleine saison haute. Trop : invendus soldés à perte en janvier, marge détruite.

**YuleCast répond à une question simple : « Combien commander, et avec quelle marge de sécurité ? »** La réponse n'est pas un chiffre mais un intervalle : la prévision médiane (P50) et la demande haute (P90) qui dimensionne le stock de sécurité.

---

## Aperçu

![Prévision vs réel](data/processed/figures/forecast_vs_real.png)

*Prévision (P50) vs réel sur le hold-out, encadrée par l'intervalle [P10, P90].*

![Zoom Noël](data/processed/figures/christmas_zoom.png)

*Zoom sur la fin d'année : le modèle capte le pic de Noël et élargit l'intervalle au moment du risque.*

![Importance des features](data/processed/figures/feature_importance.png)

*Le modèle a appris la saisonnalité hebdomadaire et l'élasticité promo.*

---

## Architecture

```mermaid
flowchart LR
    S1[Ventes POS] --> FE[Feature Engineering]
    S2[Météo] --> FE
    S3[Promotions] --> FE
    FE --> GB[LightGBM quantile]
    GB --> MF[MLflow Registry]
    MF --> API[FastAPI forecast]
    API --> DB[PostgreSQL]
    DB -.-> MF
```

**Flux :** ingest → features → train → registry → serve → monitor

---

## Résultats

Évaluation sur un hold-out temporel, jamais vu à l'entraînement.

| Métrique | Valeur | Lecture |
|---|---|---|
| WMAPE | 12,3 % | Erreur sur la masse vendue (robuste aux SKU à faible volume). |
| MASE | 0,37 | 2,7× plus précis qu'un prédicteur naïf « vendre comme il y a 7 jours ». |
| RMSE | 27,9 | Pénalise les grosses erreurs (ruptures coûteuses). |
| Couverture [P10, P90] | 72,7 % | Le réel tombe dans l'intervalle environ 73 % du temps. |

**Le pont technique → business :** l'API renvoie P50 = 198 unités et P90 = 263 unités, soit un stock de sécurité suggéré de 263. On couvre la demande haute pour éviter la rupture.

---

## Dictionnaire des features (extrait des 51)

### Saisonnalité et calendrier

| Feature | Justification métier |
|---|---|
| `lag_7`, `lag_365` | Autocorrélation : « comme il y a 1 semaine / 1 an ». |
| `roll_mean_7`, `roll_mean_30` | Niveau de demande lissé, le raisonnement du réassort. |
| `month_sin`, `month_cos` | Encodage cyclique : rend « 27 déc » et « 2 jan » voisins. |
| `days_to_christmas` | Feature signature : la demande monte vers le 25 déc. |
| `is_weekend` | Affluence en magasin physique le samedi et le dimanche. |

### Promotions

| Feature | Justification métier |
|---|---|
| `discount_pct` | Élasticité prix : un −40 % ne vend pas comme un −10 %. |
| `days_until_next_promo` | Stockpilage : la demande baisse avant une promo. |
| `days_since_last_promo` | Report : la demande retombe après une promo. |

### Météo

| Feature | Justification métier |
|---|---|
| `temp_dev_from_normal` | L'écart à la normale, pas la température brute. |
| `promo_x_cold` | Interaction : promo boisson chaude par grand froid. |

---

## Reproductibilité et anti-fuite

- Seed unique propagé à numpy et LightGBM.
- Split 100 % chronologique, avec un `assert` bloquant tout chevauchement : zéro fuite.
- Lags et rolling causaux : bornes toujours dans le passé.
- MLflow capture paramètres, seed et artefacts : chaque run est rejouable.

---

## Limites (honnêteté d'ingénieur)

| Limite | Piste |
|---|---|
| Mono-SKU (pas de cross-selling) | Modélisation hiérarchique. |
| Horizon court (≤ 30 j) | Faire décroître la feature météo avec l'horizon. |
| Couverture à 72,7 % | Quantiles P05/P95 ou calibration isotonique. |
| Features simulées en inférence | Feature store temps réel (Feast). |
| Échelle locale (pandas à 58 k lignes) | Bascule transparente vers Spark. |

---

## Démarrage rapide

```bash
# 1. Générer les données synthétiques
python scripts/generate_synthetic_data.py --n-skus 20 --n-stores 2

# 2. Construire les features
python -m src.features.pipeline

# 3. Lancer le serveur MLflow (dans un terminal à part)
mlflow server --host 127.0.0.1 --port 5000

# 4. Entraîner le modèle
python -m src.training.train

# 5. Lancer l'API de prévision
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000

# 6. Générer les graphiques
python scripts/plot_forecast.py
```

---

## Auteur

**Philippe Kirstetter-Fender**, Data Engineer, en recherche de poste en France et à l'étranger.
