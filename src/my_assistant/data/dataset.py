"""Preparación del dataset: MASSIVE es-ES + ejemplos sintéticos de WhatsApp.

MASSIVE no tiene una intención de mensajería instantánea, así que:
  * ``email_sendemail`` -> ``send_email``
  * ``calendar_set``    -> ``create_event``
  * frases que mencionan WhatsApp -> ``send_whatsapp``
  * resto de intenciones -> ``other``
y se añaden ejemplos sintéticos de WhatsApp generados con plantillas (semilla fija).
"""

from __future__ import annotations

import logging
import random
import re
from pathlib import Path

import pandas as pd

from my_assistant.labels import INTENT_MAP, OTHER, SEND_WHATSAPP

logger = logging.getLogger(__name__)

COLUMNS = ["utt", "label", "partition", "source"]
WHATSAPP_RE = re.compile(r"\b(whats ?app|wasap|guasap|whatsap|wsp|wpp)\b", re.IGNORECASE)

_NAMES = [
    "mamá", "papá", "juan", "maría", "lucía", "carlos", "ana", "pedro", "laura", "javier",
    "marta", "pablo", "sofía", "diego", "elena", "mi hermano", "mi hermana", "el abuelo",
    "la abuela", "mi jefe", "alberto", "irene", "raúl", "nuria", "el grupo de clase",
    "el grupo de la familia", "andrés", "carmen", "jorge", "paula",
]
_MESSAGES = [
    "que llego tarde", "que ya estoy en casa", "que me llame cuando pueda", "feliz cumpleaños",
    "que nos vemos a las ocho", "que he salido del trabajo", "que compre pan", "buenos días",
    "que voy de camino", "que la reunión se ha cancelado", "gracias por todo",
    "que llevo la cena", "que estoy en el atasco", "si quedamos mañana", "que le quiero",
    "que mañana no puedo", "dónde estás", "que ya he aparcado", "que traiga las llaves",
    "que el examen ha ido bien", "que me espere en la puerta", "que llego en diez minutos",
]
_TEMPLATES = [
    "manda un whatsapp a {name} diciendo {msg}",
    "envía un whatsapp a {name} {msg}",
    "escribe a {name} por whatsapp {msg}",
    "mándale un wasap a {name} {msg}",
    "dile a {name} por whatsapp {msg}",
    "whatsapp a {name} {msg}",
    "envía un mensaje de whatsapp a {name} diciendo {msg}",
    "manda un mensaje a {name} {msg}",
    "envíale un mensaje a {name} diciendo {msg}",
    "escríbele a {name} {msg}",
    "mándale un mensaje por whatsapp a {name} que diga {msg}",
    "puedes mandar un whatsapp a {name} {msg}",
    "quiero enviar un whatsapp a {name}",
    "abre whatsapp y escribe a {name} {msg}",
    "contesta a {name} por whatsapp {msg}",
    "manda un audio de whatsapp a {name}",
    "por favor envía a {name} un mensaje {msg}",
    "avisa a {name} por whatsapp {msg}",
    "mensaje a {name} {msg}",
    "escribe en el grupo {msg}",
]


def load_raw(path: Path) -> pd.DataFrame:
    """Lee el fichero JSONL de MASSIVE y deja las columnas útiles.

    Args:
        path: Ruta al ``.jsonl`` de MASSIVE (p. ej. ``data/raw/es-ES.jsonl``).

    Returns:
        DataFrame con las columnas ``utt``, ``intent`` y ``partition``.

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si faltan columnas obligatorias.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Descarga MASSIVE (es-ES.jsonl) en data/raw/ (ver README)."
        )
    df = pd.read_json(path, lines=True)
    missing = {"utt", "intent", "partition"} - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {path}: {missing}")
    logger.info("Leídas %d filas de %s", len(df), path)
    return df[["utt", "intent", "partition"]]


def map_label(intent: str, utt: str) -> str:
    """Traduce una intención de MASSIVE a una etiqueta del asistente.

    Las frases que mencionan WhatsApp se etiquetan como ``send_whatsapp`` sea cual sea su intención.

    Args:
        intent: Intención original de MASSIVE (p. ej. ``email_sendemail``).
        utt: Frase del usuario.

    Returns:
        Una de ``send_email``, ``create_event``, ``send_whatsapp`` u ``other``.
    """
    if WHATSAPP_RE.search(utt):
        return SEND_WHATSAPP
    return INTENT_MAP.get(intent, OTHER)


def generate_whatsapp_examples(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Genera frases sintéticas de envío de WhatsApp a partir de plantillas.

    Args:
        n: Número de frases únicas a generar.
        seed: Semilla para que el resultado sea reproducible.

    Returns:
        DataFrame con columnas ``COLUMNS``, etiqueta ``send_whatsapp`` y reparto
        train/dev/test aproximado de 70/15/15.
    """
    rng = random.Random(seed)
    utts: set[str] = set()
    attempts = 0
    while len(utts) < n and attempts < n * 20:
        attempts += 1
        tpl = rng.choice(_TEMPLATES)
        utts.add(tpl.format(name=rng.choice(_NAMES), msg=rng.choice(_MESSAGES)))
    rows = []
    for utt in sorted(utts):
        r = rng.random()
        partition = "train" if r < 0.70 else "dev" if r < 0.85 else "test"
        rows.append({"utt": utt, "label": SEND_WHATSAPP, "partition": partition, "source": "synthetic"})
    return pd.DataFrame(rows, columns=COLUMNS)


def build_dataset(raw: pd.DataFrame, n_synthetic: int = 600, seed: int = 42) -> pd.DataFrame:
    """Limpia MASSIVE, mapea etiquetas, añade los ejemplos sintéticos y elimina duplicados.

    Args:
        raw: DataFrame devuelto por ``load_raw``.
        n_synthetic: Número de frases sintéticas de WhatsApp a añadir.
        seed: Semilla de la generación sintética.

    Returns:
        DataFrame con columnas ``utt``, ``label``, ``partition`` y ``source`` (``massive``/``synthetic``).
    """
    df = raw.copy()
    df["utt"] = df["utt"].astype(str).str.strip().str.lower()
    df = df[df["utt"] != ""]
    df["label"] = [map_label(i, u) for i, u in zip(df["intent"], df["utt"], strict=True)]
    df["source"] = "massive"
    df = df[COLUMNS]
    synthetic = generate_whatsapp_examples(n_synthetic, seed)
    out = pd.concat([df, synthetic], ignore_index=True)
    before = len(out)
    out = out.drop_duplicates(subset=["utt"]).reset_index(drop=True)
    logger.info("Eliminados %d duplicados", before - len(out))
    logger.info("Distribución de etiquetas:\n%s", out["label"].value_counts().to_string())
    return out


def prepare(raw_path: Path, out_path: Path, n_synthetic: int = 600, seed: int = 42) -> pd.DataFrame:
    """Paso ``prepare`` del pipeline: lee MASSIVE, construye el dataset y lo guarda en CSV.

    Args:
        raw_path: Ruta al ``.jsonl`` de MASSIVE.
        out_path: Ruta del CSV de salida.
        n_synthetic: Número de frases sintéticas de WhatsApp.
        seed: Semilla de la generación sintética.

    Returns:
        El dataset construido.
    """
    df =build_dataset(load_raw(raw_path), n_synthetic=n_synthetic, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Dataset guardado en %s (%d filas)", out_path, len(df))
    return df


def load_processed(path: Path) -> pd.DataFrame:
    """Carga el dataset procesado generado por ``prepare``.

    Args:
        path: Ruta al CSV procesado.

    Returns:
        DataFrame con columnas ``utt``, ``label``, ``partition`` y ``source``.

    Raises:
        FileNotFoundError: Si aún no se ha ejecutado ``prepare``.
    """
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero: my-assistant prepare")
    return pd.read_csv(path, encoding="utf-8")
