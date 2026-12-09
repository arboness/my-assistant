"""Carga del modelo sklearn e inferencia."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from my_assistant.labels import OTHER

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IntentPrediction:
    """Resultado de clasificar una frase.

    Attributes:
        label: Etiqueta final (``other`` si la confianza no supera el umbral).
        confidence: Probabilidad de la clase más probable.
        raw_label: Clase más probable antes de aplicar el umbral.
    """

    label: str
    confidence: float
    raw_label: str


class IntentClassifier:
    """Envoltorio del pipeline sklearn con umbral de confianza."""

    def __init__(self, pipeline: Pipeline, threshold: float = 0.5) -> None:
        """Crea el clasificador.

        Args:
            pipeline: Pipeline sklearn entrenado con ``predict_proba``.
            threshold: Confianza mínima para aceptar la clase; por debajo se devuelve ``other``.
        """
        self.pipeline = pipeline
        self.threshold = threshold

    @classmethod
    def load(cls, path: Path, threshold: float = 0.5) -> IntentClassifier:
        """Carga un modelo guardado con ``joblib``.

        Args:
            path: Ruta al ``.joblib``.
            threshold: Umbral de confianza.

        Returns:
            El clasificador cargado.

        Raises:
            FileNotFoundError: Si el modelo no existe (hay que ejecutar ``train``).
        """
        if not path.exists():
            raise FileNotFoundError(f"No existe el modelo {path}. Ejecuta: my-assistant train")
        logger.info("Cargando modelo desde %s", path)
        return cls(joblib.load(path), threshold)

    def probabilities(self, text: str) -> dict[str, float]:
        """Probabilidad de cada clase para una frase (sin aplicar el umbral).

        Args:
            text: Frase del usuario (se normaliza a minúsculas).

        Returns:
            Diccionario ``{etiqueta: probabilidad}`` ordenado de mayor a menor.
        """
        text = (text or "").strip().lower()
        if not text:
            return {OTHER: 1.0}
        proba = self.pipeline.predict_proba([text])[0]
        pairs = sorted(zip(self.pipeline.classes_, proba, strict=True), key=lambda p: -p[1])
        return {str(label): round(float(p), 4) for label, p in pairs}

    def predict(self, text: str) -> IntentPrediction:
        """Clasifica una frase.

        Args:
            text: Frase del usuario (se normaliza a minúsculas).

        Returns:
            La predicción; un texto vacío se clasifica como ``other`` con confianza 1.
        """
        text = (text or "").strip().lower()
        if not text:
            return IntentPrediction(OTHER, 1.0, OTHER)
        proba = self.pipeline.predict_proba([text])[0]
        idx = int(proba.argmax())
        raw_label = str(self.pipeline.classes_[idx])
        confidence = float(proba[idx])
        label = raw_label if confidence >= self.threshold else OTHER
        return IntentPrediction(label, round(confidence, 4), raw_label)
