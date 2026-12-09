"""Evaluación fuera de distribución y reentrenamiento con las acciones confirmadas.

* ``data/real/real_test.csv``: frases independientes de las plantillas de entrenamiento. Solo se usan para
  evaluar; dan un F1 sin el sesgo de las frases sintéticas de WhatsApp.
* Las acciones **confirmadas** en la app (SQLite) son frases etiquetadas por una persona: se añaden
  al entrenamiento con ``retrain``, excluyendo las que estén en el test real para no contaminarlo.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from my_assistant.ai.client import AIClient
from my_assistant.labels import LABELS
from my_assistant.model.predict import IntentClassifier

logger = logging.getLogger(__name__)


def _norm(text: str) -> str:
    """Normaliza una frase para comparar duplicados (minúsculas y espacios simples)."""
    return " ".join(str(text).lower().split())


def load_real(path: Path) -> pd.DataFrame:
    """Carga y valida el test set fuera de distribución.

    Args:
        path: CSV con columnas ``text`` y ``label`` (``author`` opcional).

    Returns:
        DataFrame con ``text`` y ``label`` (filas vacías descartadas).

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si faltan columnas, hay etiquetas desconocidas o no hay ninguna frase.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"No existe {path}")
    df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: faltan las columnas {sorted(missing)}")
    df["text"] = df["text"].str.strip()
    df["label"] = df["label"].str.strip()
    df = df[df["text"] != ""]
    unknown = sorted(set(df["label"]) - set(LABELS))
    if unknown:
        raise ValueError(f"{path}: etiquetas desconocidas {unknown}; usa {LABELS}")
    if df.empty:
        raise ValueError(f"{path} no tiene frases todavía: ver data/real/README.md")
    return df.reset_index(drop=True)


def _scores(y_true: list[str], y_pred: list[str]) -> dict:
    """Accuracy, F1 macro, F1 por clase y matriz de confusión."""
    present = [label for label in LABELS if label in set(y_true) | set(y_pred)]
    per_class = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "f1_per_class": {label: round(float(f), 4) for label, f in zip(present, per_class, strict=True)},
        "confusion": {
            "labels": present,
            "matrix": confusion_matrix(y_true, y_pred, labels=present).tolist(),
        },
    }


def _by_author(authors: list[str], y_true: list[str], y_pred: list[str]) -> dict:
    """Accuracy y recall por clase para cada autor (p. ej. frases escritas a mano frente a generadas)."""
    out = {}
    for author in sorted(set(authors)):
        idx = [i for i, a in enumerate(authors) if a == author]
        t, p = [y_true[i] for i in idx], [y_pred[i] for i in idx]
        out[author] = {
            "n": len(idx),
            "accuracy": round(sum(a == b for a, b in zip(t, p, strict=True)) / len(idx), 4),
            "recall_per_class": {
                label: round(sum(a == b == label for a, b in zip(t, p, strict=True)) / t.count(label), 4)
                for label in LABELS
                if label in t
            },
        }
    return out


def evaluate_real(
    classifier: IntentClassifier,
    df: pd.DataFrame,
    ai_client: AIClient | None = None,
    max_errors: int = 30,
    ai_pause: float = 0.0,
) -> dict:
    """Evalúa sklearn (y opcionalmente el LLM) sobre el test fuera de distribución.

    Args:
        classifier: Modelo sklearn con su umbral de confianza.
        df: Frases del test (``load_real``); si tiene columna ``author`` se desglosa por autor.
        ai_client: Si se da, también se mide la tarea que decide el LLM (llama a la API una vez por frase).
        max_errors: Número máximo de fallos de sklearn que se guardan como ejemplo.
        ai_pause: Segundos de espera entre llamadas al LLM (para respetar su límite de peticiones).

    Returns:
        Métricas serializables a JSON (``n``, ``support``, ``f1_macro``, ``f1_per_class``, ``errors``...).
    """
    texts, y_true = df["text"].tolist(), df["label"].tolist()
    preds = [classifier.predict(t) for t in texts]
    y_pred = [p.label for p in preds]
    result = {
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n": len(texts),
        "support": {label: y_true.count(label) for label in LABELS if label in y_true},
        **_scores(y_true, y_pred),
        "errors": [
            {"text": t, "label": y, "predicted": p.label, "confidence": round(p.confidence, 3)}
            for t, y, p in zip(texts, y_true, preds, strict=True)
            if y != p.label
        ][:max_errors],
    }
    authors = df["author"].tolist() if "author" in df.columns else None
    if authors:
        result["by_author"] = _by_author(authors, y_true, y_pred)
    if ai_client is not None:
        analyses = []
        for i, (t, p) in enumerate(zip(texts, preds, strict=True)):
            if i and ai_pause:
                time.sleep(ai_pause)
            analyses.append(ai_client.analyze(t, p.label))
        ai_pred = [a.intent for a in analyses]
        # Si el LLM falla, FallbackAIClient devuelve la tarea de sklearn: se cuenta aparte
        fallbacks = sum(a.source != ai_client.name for a in analyses)
        result["ai"] = {"provider": ai_client.name, "fallbacks": fallbacks, **_scores(y_true, ai_pred)}
        if authors:
            result["ai"]["by_author"] = _by_author(authors, y_true, ai_pred)
    logger.info("Test fuera de distribución (n=%d): sklearn f1_macro=%.4f", result["n"], result["f1_macro"])
    return result


def build_retrain_dataset(
    df: pd.DataFrame, examples: list[dict], exclude_texts: list[str] | None = None
) -> tuple[pd.DataFrame, int]:
    """Añade al dataset procesado las frases confirmadas en la app.

    Las frases se añaden a la partición ``train`` con ``source="app"``. Se descartan las que ya
    estén en el dataset y las que aparezcan en el test real (para no contaminar la evaluación).

    Args:
        df: Dataset procesado (``utt``, ``label``, ``partition``, ``source``).
        examples: Frases confirmadas (``text``, ``label``), de ``Repository.labeled_examples``.
        exclude_texts: Frases que no se pueden usar para entrenar (test real).

    Returns:
        El dataset ampliado y el número de frases añadidas.
    """
    seen = {_norm(u) for u in df["utt"]} | {_norm(t) for t in (exclude_texts or [])}
    rows = []
    for ex in examples:
        key = _norm(ex["text"])
        if key and key not in seen and ex["label"] in LABELS:
            seen.add(key)
            rows.append({"utt": key, "label": ex["label"], "partition": "train", "source": "app"})
    if not rows:
        return df, 0
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True), len(rows)
