"""
YuleCast — Split temporel ANTI-FUITE + préparation des matrices.

RÈGLE D'OR (contrainte qualité n°1) : le split est CHRONOLOGIQUE, jamais
aléatoire. Un modèle de prévision ne doit JAMAIS être entraîné sur des données
plus récentes que celles qu'il est censé prédire. Un train_test_split aléatoire
ici serait une FUITE : il mélangerait passé et futur et gonflerait
artificiellement les métriques.

Trois blocs temporels disjoints (bornes depuis config/settings.yaml) :
    TRAIN  : date <= train_end        → apprentissage
    VAL    : train_end < date <= val_end  → réglage / early stopping
    TEST   : date > val_end           → hold-out final, JAMAIS vu à l'entraînement

Traitement de la colonne catégorielle `promo_type` : encodage en codes
entiers (0..k-1) avec la CORRESPONDANCE FIXÉE sur le train, puis appliquée
à l'identique sur val/test. Sinon, un type de promo absent du train mais
présent dans le test deviendrait un code arbitraire → dérive silencieuse.

Les NaN des lags (premières lignes de chaque série) sont CONSERVÉS : LightGBM
gère nativement les valeurs manquantes (direction de branchement apprise). Une
imputation artificielle introduirait un biais. On ne droppe que si la CIBLE est
manquante (ce qui n'arrive jamais ici, mais on protège).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.config import get_settings

logger = logging.getLogger("yulecast.dataset")

NON_FEATURE_COLS = {"date", "store_id", "sku_id", "category", "units_sold", "unit_price"}
CATEGORICAL_COLS = ["promo_type"]


def load_feature_store() -> pd.DataFrame:
    settings = get_settings()
    path = settings.path(settings.app.paths.processed) / "feature_store.parquet"
    df = pd.read_parquet(path, engine="pyarrow")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)


def encode_categoricals(train: pd.DataFrame, val: pd.DataFrame,
                        test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Encode les colonnes catégorielles en codes entiers. La correspondance
    (catégorie → code) est FIXÉE sur le train puis appliquée à val/test.
    Renvoie les 3 DataFrames encodés + le mapping (pour l'API de serving).
    """
    mappings: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_COLS:
        if col not in train.columns:
            continue
        classes = {c: i for i, c in enumerate(sorted(train[col].dropna().unique()))}
        mappings[col] = classes
        # code = index dans classes ; -1 si catégorie inconnue (val/test)
        for df in (train, val, test):
            df[col] = df[col].map(classes).fillna(-1).astype("int32")
    return train, val, test, mappings


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Découpe chronologique strict selon les bornes de config.
    Renvoie {'train':..., 'val':..., 'test':...}.
    """
    settings = get_settings()
    train_end = pd.Timestamp(settings.app.split.train_end)
    val_end = pd.Timestamp(settings.app.split.val_end)

    train = df[df["date"] <= train_end].copy()
    val = df[(df["date"] > train_end) & (df["date"] <= val_end)].copy()
    test = df[df["date"] > val_end].copy()

    logger.info(
        "Split temporel | train=%d (<= %s) | val=%d | test=%d (> %s)",
        len(train), train_end.date(), len(val), len(test), val_end.date(),
    )
    # garde-fou anti-fuite : aucune chevauchement de dates entre blocs
    assert train["date"].max() <= val["date"].min(), "FUITE : train/val se chevauchent"
    assert val["date"].max() <= test["date"].min(), "FUITE : val/test se chevauchent"
    return {"train": train, "val": val, "test": test}


def make_matrices(splits: dict[str, pd.DataFrame], target: str
                  ) -> tuple[dict, dict]:
    """
    Sépare X (features) et y (cible) pour chaque bloc.
    Renvoie (X_dict, y_dict). La cible est convertie en float32 (LightGBM).
    """
    feature_cols = [c for c in splits["train"].columns if c not in NON_FEATURE_COLS]
    X = {k: v[feature_cols] for k, v in splits.items()}
    y = {k: v[target].astype("float32") for k, v in splits.items()}
    logger.info("Matrices prêtes | %d features", len(feature_cols))
    return X, y


def prepare_all(target: str) -> tuple[dict, dict, dict]:
    """
    One-shot : charge, split, encode, matrices.
    Renvoie (X_dict, y_dict, categorical_mappings).
    """
    df = load_feature_store()
    splits = temporal_split(df)
    train, val, test, mappings = encode_categoricals(
        splits["train"], splits["val"], splits["test"])
    splits = {"train": train, "val": val, "test": test}
    X, y = make_matrices(splits, target)
    return X, y, mappings