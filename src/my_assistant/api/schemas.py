"""Contrato de la API (pydantic): cuerpos de petición y respuesta de cada endpoint.

Los modelos aparecen documentados en ``/docs`` (OpenAPI). ``CONTRACT_VERSION`` se incluye en
las respuestas de ``/api/predict`` y ``/api/analyze`` para que un cliente detecte cambios.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CONTRACT_VERSION = "1.0"

Intent = Literal["send_email", "create_event", "send_whatsapp", "other"]


class TextRequest(BaseModel):
    """Cuerpo de ``POST /api/predict`` y ``POST /api/analyze``."""

    text: str = Field(..., min_length=1, max_length=1000, examples=["manda un wasap a mamá que llego tarde"])


class ChatRequest(BaseModel):
    """Cuerpo de ``POST /api/chat``."""

    message: str = Field(..., min_length=1, max_length=1000)


class ConfirmRequest(BaseModel):
    """Cuerpo de ``POST /api/confirm``.

    ``fields`` permite corregir los campos de la tarjeta antes de confirmar; se vuelven a validar.
    """

    action_id: str
    confirmed: bool
    fields: dict[str, str] | None = None


class PredictResponse(BaseModel):
    """Respuesta de ``POST /api/predict``: solo el modelo sklearn."""

    contract_version: str = CONTRACT_VERSION
    label: Intent = Field(description="Tarea tras aplicar el umbral de confianza")
    raw_label: Intent = Field(description="Clase más probable antes del umbral")
    confidence: float
    threshold: float
    probabilities: dict[str, float]


class SklearnPrediction(BaseModel):
    """Predicción de sklearn incluida en ``/api/analyze``."""

    label: Intent
    confidence: float


class AnalyzeResponse(BaseModel):
    """Respuesta de ``POST /api/analyze``: sklearn + LLM + validación, sin crear acción."""

    contract_version: str = CONTRACT_VERSION
    intent: Intent
    intent_label: str
    intent_source: str = Field(description="Quién decidió la tarea: groq o sklearn")
    provider: str
    actionable: bool
    sklearn: SklearnPrediction
    fields: dict[str, str]
    missing: list[str] = Field(description="Campos obligatorios que faltan")
    warnings: list[str]
