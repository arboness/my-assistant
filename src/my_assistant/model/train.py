"""Entrenamiento del clasificador de intención (TF-IDF de palabras y caracteres + LogisticRegression)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from my_assistant.labels import LABELS

logger = logging.getLogger(__name__)


def build_pipeline(C: float = 10.0, char_ngrams: bool = True) -> Pipeline:
    """Crea el pipeline TF-IDF + regresión logística balanceada.

    Combina n-gramas de palabras (1-2) con n-gramas de caracteres (2-5, dentro de cada palabra).
    Los de caracteres permiten reconocer grafías que no aparecen en el entrenamiento pero comparten
    trozos con las que sí («wasap», «wsp», «whats» frente a «whatsapp»).

    Args:
        C: Inverso de la regularización de ``LogisticRegression``.
        char_ngrams: Añadir los n-gramas de caracteres (``False`` = modelo del Proyecto II).

    Returns:
        Pipeline de sklearn sin entrenar.
    """
    words = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)
    if char_ngrams:
        chars = TfidfVectorizer(
            strip_accents="unicode", analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2
        )
        features = FeatureUnion([("words", words), ("chars", chars)])
    else:
        features = words
    return Pipeline(
        [
            ("tfidf", features),
            ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
        ]
    )


def _evaluate(pipe: Pipeline, X: pd.Series, y: pd.Series) -> dict:
    """Calcula accuracy, F1 macro y el informe por clase.

    Args:
        pipe: Pipeline entrenado.
        X: Frases de evaluación.
        y: Etiquetas reales.

    Returns:
        Diccionario con ``accuracy``, ``f1_macro`` y ``report`` (``classification_report`` en dict).
    """
    pred = pipe.predict(X)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1_macro": round(float(f1_score(y, pred, average="macro")), 4),
        "report": classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0),
    }


def train(
    df: pd.DataFrame,
    model_path: Path,
    metrics_path: Path | None = None,
    c_grid: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0),
) -> dict:
    """Paso ``train`` del pipeline: elige C en dev, reentrena en train+dev, evalúa en test y guarda.

    Args:
        df: Dataset con columnas ``utt``, ``label`` y ``partition`` (train/dev/test).
        model_path: Dónde guardar el pipeline con ``joblib``.
        metrics_path: Dónde guardar las métricas en JSON (``None`` = no guardar).
        c_grid: Valores de C a probar.

    Returns:
        Diccionario de métricas (mejor C, F1 en dev, tamaños y métricas en test).

    Raises:
        ValueError: Si alguna partición está vacía.
    """
    train_df = df[df["partition"] == "train"]
    dev_df = df[df["partition"] == "dev"]
    test_df = df[df["partition"] == "test"]
    if train_df.empty or dev_df.empty or test_df.empty:
        raise ValueError("El dataset necesita particiones train, dev y test no vacías")
    logger.info("Tamaños -> train=%d dev=%d test=%d", len(train_df), len(dev_df), len(test_df))

    best_c, best_f1 = c_grid[0], -1.0
    for c in c_grid:
        pipe = build_pipeline(C=c).fit(train_df["utt"], train_df["label"])
        f1 = f1_score(dev_df["label"], pipe.predict(dev_df["utt"]), average="macro")
        logger.info("C=%-5s f1_macro(dev)=%.4f", c, f1)
        if f1 > best_f1:
            best_c, best_f1 = c, f1

    full = pd.concat([train_df, dev_df])
    pipe = build_pipeline(C=best_c).fit(full["utt"], full["label"])
    test_metrics = _evaluate(pipe, test_df["utt"], test_df["label"])
    logger.info("Test -> accuracy=%.4f f1_macro=%.4f", test_metrics["accuracy"], test_metrics["f1_macro"])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    logger.info("Modelo guardado en %s", model_path)

    metrics = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "best_C": best_c,
        "dev_f1_macro": round(float(best_f1), 4),
        "sizes": {"train": len(train_df), "dev": len(dev_df), "test": len(test_df)},
        "test": test_metrics,
    }
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Métricas guardadas en %s", metrics_path)
    return metrics
