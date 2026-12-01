"""
YuleCast — Visualisation "vitrine" pour portfolio / README.

Produit 3 PNG parlants pour un recruteur :
    1. forecast_vs_real.png   : prevision vs reel + intervalle [P10,P90] (global)
    2. christmas_zoom.png     : zoom nov-dec (le pic de Noel, le sujet metier)
    3. feature_importance.png : top features (interpretabilite du modele)

Design : pandas + matplotlib purs (zero Spark, zero friction d'environnement).
Reutilise le modele enregistre par train.py (model_p10/p50/p90.txt) pour
predire sur le TEST set (hold-out jamais vu a l'entrainement) -> la courbe est
HONNETE, pas une prediction sur les donnees d'entrainement.

USAGE :
    python scripts/plot_forecast.py
Sortie : data/processed/figures/*.png
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Bootstrap (filet de securite si le projet n'est pas installe en -e)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")  # rendu fichier sans fenetre (headless, fiable)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb

from src.training.dataset import (
    NON_FEATURE_COLS, load_feature_store, temporal_split, encode_categoricals,
)
from src.utils.config import apply_seed, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("yulecast.plot")

# Palette sobre et lisible (modele clair, metier)
C_REAL = "#1f4e79"   # bleu profond = reel
C_P50 = "#c0392b"    # rouge = prevision centrale
C_BAND = "#e67e22"   # orange = intervalle de confiance
C_GRID = "#d5d8dc"

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.grid": True,
    "grid.color": C_GRID,
    "grid.alpha": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


# ============================================================
# Chargement modele + predictions sur le TEST set
# ============================================================
def _load_models(settings) -> dict:
    """Recharge les 3 boosters via le MLflow Registry (backend-agnostique)."""
    from src.serving.model_loader import get_bundle
    bundle = get_bundle()          # résout Production/Latest + télécharge les artefacts
    logger.info("Modeles charges depuis le Registry (%d quantiles)", len(bundle.models))
    return bundle.models


def predict_test() -> pd.DataFrame:
    """Predit P10/P50/P90 sur le test set (hold-out) -> df avec date + reel + preds."""
    settings = get_settings()
    apply_seed()
    target = settings.app.model.target

    df = load_feature_store()
    splits = temporal_split(df)
    train, val, test, mappings = encode_categoricals(
        splits["train"], splits["val"], splits["test"])
    feature_cols = [c for c in train.columns if c not in NON_FEATURE_COLS]

    models = _load_models(settings)
    X = test[feature_cols]
    out = test[["date", "store_id", "sku_id", target]].copy()
    for alpha, model in models.items():
        out[f"p{int(alpha*100)}"] = np.clip(model.predict(X), 0, None)
    return out.rename(columns={target: "real"})


def _aggregate_daily(pred: pd.DataFrame) -> pd.DataFrame:
    """Somme par jour (tous SKU/magasins) -> courbe lisible au niveau global."""
    g = pred.groupby("date").agg(
        real=("real", "sum"),
        p50=("p50", "sum"),
        p10=("p10", "sum"),
        p90=("p90", "sum"),
    ).reset_index()
    return g


# ============================================================
# Figure 1 : prevision vs reel (global) + intervalle
# ============================================================
def plot_forecast_vs_real(pred: pd.DataFrame, out_dir: Path) -> Path:
    daily = _aggregate_daily(pred)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(daily["date"], daily["p10"], daily["p90"],
                    color=C_BAND, alpha=0.25, label="Intervalle [P10, P90]")
    ax.plot(daily["date"], daily["real"], color=C_REAL, lw=1.4, label="Reel")
    ax.plot(daily["date"], daily["p50"], color=C_P50, lw=1.4, ls="--",
            label="Prevision (P50)")
    ax.set_title("YuleCast — Prevision de demande vs reel (hold-out test)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Unites vendues (somme journaliere)")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    path = out_dir / "forecast_vs_real.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Figure ecrite -> %s", path)
    return path


# ============================================================
# Figure 2 : zoom Noel (nov-dec) — le sujet metier
# ============================================================
def plot_christmas_zoom(pred: pd.DataFrame, out_dir: Path) -> Path:
    daily = _aggregate_daily(pred)
    # on garde les mois nov+dec de l'annee la plus recente du test
    daily["month"] = daily["date"].dt.month
    daily["year"] = daily["date"].dt.year
    last_year = daily["year"].max()
    zoom = daily[(daily["year"] == last_year) & (daily["month"].isin([11, 12]))]
    if zoom.empty:  # fallback : nov-dec de n'importe quelle annee dispo
        zoom = daily[daily["month"].isin([11, 12])].tail(60)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(zoom["date"], zoom["p10"], zoom["p90"],
                    color=C_BAND, alpha=0.3, label="Intervalle [P10, P90]")
    ax.plot(zoom["date"], zoom["real"], color=C_REAL, lw=1.8, marker="o",
            ms=3, label="Reel")
    ax.plot(zoom["date"], zoom["p50"], color=C_P50, lw=1.8, ls="--",
            marker="x", ms=5, label="Prevision (P50)")
    # ligne du 25 dec pour ancrer le regard sur le pic
    ax.axvline(pd.Timestamp(f"{last_year}-12-25"), color="#7f8c8d", ls=":",
               label="25 decembre")
    ax.set_title(f"Zoom Noel {last_year} — le modele capte le pic de fin d'annee",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Unites vendues (somme journaliere)")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    path = out_dir / "christmas_zoom.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Figure ecrite -> %s", path)
    return path


# ============================================================
# Figure 3 : top features (interpretabilite)
# ============================================================
def plot_feature_importance(out_dir: Path) -> Path | None:
    """Lit feature_importance.csv loggue par train.py (a la racine ou mlruns)."""
    src = Path("feature_importance.csv")
    if not src.exists():
        hits = list(Path("mlruns").glob("*/*/artifacts/feature_importance.csv"))
        src = hits[0] if hits else None
    if src is None:
        logger.warning("feature_importance.csv introuvable — figure 3 ignoree.")
        return None

    imp = pd.read_csv(src).head(12).iloc[::-1]  # top 12, horizontal
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp["feature"], imp["importance"], color=C_REAL)
    ax.set_title("Top features du modele (importance par gain)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Gain (reduction d'erreur cumulee)")
    fig.tight_layout()
    path = out_dir / "feature_importance.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Figure ecrite -> %s", path)
    return path


# ============================================================
# Main
# ============================================================
def main() -> None:
    settings = get_settings()
    out_dir = settings.path(settings.app.paths.processed) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred = predict_test()
    logger.info("Predictions test pretes | %d lignes", len(pred))

    plot_forecast_vs_real(pred, out_dir)
    plot_christmas_zoom(pred, out_dir)
    plot_feature_importance(out_dir)

    logger.info("✅ Figures generees dans %s", out_dir)


if __name__ == "__main__":
    main()