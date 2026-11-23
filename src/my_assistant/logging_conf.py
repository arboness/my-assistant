"""Configuración de logs: consola + fichero rotativo en logs/."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Configura el logger raíz con salida a consola y, opcionalmente, a fichero rotativo.

    Es idempotente: las llamadas posteriores a la primera no hacen nada.

    Args:
        level: Nivel de log (``DEBUG``, ``INFO``, ``WARNING``...).
        log_dir: Carpeta donde escribir ``my_assistant.log`` (1 MB x 3 copias). ``None`` = solo consola.
    """
    global _configured
    if _configured:
        return
    root = logging.getLogger()
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "my_assistant.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    _configured = True
