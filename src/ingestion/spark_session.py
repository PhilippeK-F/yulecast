"""
YuleCast — Factory SparkSession.

Garantit :
  - auto-détection de JAVA_HOME (Windows/Adoptium) → plus besoin de la
    variable d'env dans chaque terminal (fix durable du JAVA_GATEWAY_EXITED)
  - une seule SparkSession par process (singleton propre)
  - l'injection de la config (master, mémoire, AQE, partitions)
  - timezone SQL cohérente (Europe/Paris) → features jour/semaine/mois et
    split chronologique alignés sur le calendrier magasin, pas UTC
  - Arrow activé pour les pandas_udf

NOTE reproductibilité : Spark n'expose PAS de seed global natif. La
déterminisme vient de : (1) l'ordre des transformations, (2) np.random seedé
via apply_seed() dans chaque UDF, (3) le seed maître passé à LightGBM.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

# ============================================================
# 0. Bootstrap JAVA_HOME (AVANT tout import pyspark)
#    Fix durable du "JAVA_GATEWAY_EXITED" sous Windows : si la variable
#    d'env est absente, on la déduit du dossier Adoptium standard.
# ============================================================
def _ensure_java_home() -> None:
    current = os.environ.get("JAVA_HOME")
    if current and (Path(current) / "bin" / "java.exe").exists():
        return  # déjà bon

    # Fallback : premier JDK 17 trouvé dans le dossier Adoptium
    adoptium = Path("C:/Program Files/Eclipse Adoptium")
    if adoptium.exists():
        candidates = sorted(adoptium.glob("jdk-17*"), reverse=True)
        if candidates:
            jdk = candidates[0]
            os.environ["JAVA_HOME"] = str(jdk)
            os.environ["PATH"] = str(jdk / "bin") + os.pathsep + os.environ.get("PATH", "")
            logger.info("JAVA_HOME auto-detecte : %s", jdk)
            return
    logger.warning("JAVA_HOME introuvable : Spark risque d'echouer (installe JDK 17).")


_ensure_java_home()  # exécuté à l'import, avant pyspark

# Imports Spark APRÈS le bootstrap JAVA_HOME
from pyspark.sql import SparkSession  # noqa: E402

from src.utils.config import get_settings  # noqa: E402

# État du singleton (SparkSession n'expose pas d'attribut .stopped en 3.5)
_session: SparkSession | None = None
_session_stopped: bool = False


def _build_spark(app_name: str = "yulecast") -> SparkSession:
    """Construit la SparkSession depuis la config centralisée."""
    cfg = get_settings().app.spark

    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(cfg.master)
        .config("spark.driver.memory", cfg.driver_memory)
        .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
        .config("spark.sql.adaptive.enabled", str(cfg.adaptive_enabled).lower())
        .config("spark.sql.adaptive.coalescePartitions.enabled",
                str(cfg.adaptive_enabled).lower())
        .config("spark.sql.session.timeZone", get_settings().app.project.timezone)
        .config("spark.sql.datetime.java8API.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.showConsoleProgress", "false")
    )
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    logger.info(
        "SparkSession prete | version=%s master=%s tz=%s",
        session.version, cfg.master, get_settings().app.project.timezone,
    )
    return session


def get_spark(app_name: str = "yulecast") -> SparkSession:
    """Singleton : retourne la session existante ou la cree une fois."""
    global _session, _session_stopped
    if _session is None or _session_stopped:
        _session = _build_spark(app_name)
        _session_stopped = False
    return _session


@contextmanager
def spark_session(app_name: str = "yulecast") -> Iterator[SparkSession]:
    """Contexte pour scripts/jobs (la session est geree par le singleton)."""
    session = get_spark(app_name)
    try:
        yield session
    finally:
        pass


def stop_spark() -> None:
    """Arret explicite (fin de job batch ou fixture pytest)."""
    global _session, _session_stopped
    if _session is not None and not _session_stopped:
        _session.stop()
        _session_stopped = True
        logger.info("SparkSession arrete.")
    _session = None


def spark_info() -> dict[str, str]:
    """Snapshot de config pour tracabilite MLflow (logue en params)."""
    cfg = get_settings().app.spark
    session = get_spark()
    return {
        "spark_version": session.version,
        "spark_master": cfg.master,
        "spark_driver_memory": cfg.driver_memory,
        "spark_shuffle_partitions": str(cfg.shuffle_partitions),
        "spark_adaptive": str(cfg.adaptive_enabled),
        "spark_timezone": get_settings().app.project.timezone,
    }