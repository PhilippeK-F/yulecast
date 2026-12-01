"""YuleCast — Schémas Pydantic de l'API (contrat request/response)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    store_id: str = Field(..., examples=["STORE_01"])
    sku_id: str = Field(..., examples=["SKU_0001"])
    horizon_days: int = Field(7, ge=1, le=30, description="Jours à prédire")


class ForecastPoint(BaseModel):
    date: str
    p10: float = Field(..., description="Prévision basse (10e percentile)")
    p50: float = Field(..., description="Prévision centrale (médiane)")
    p90: float = Field(..., description="Prévision haute (90e percentile)")
    stock_safety_suggestion: float = Field(
        ..., description="Stock suggéré = P90 (couvre la demande haute)"
    )


class ForecastResponse(BaseModel):
    store_id: str
    sku_id: str
    model_version: str
    n_features: int
    forecasts: list[ForecastPoint]