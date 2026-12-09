"""Configuración de logs: consola + fichero rotativo en logs/ + memoria (para el dashboard)."""

from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


class RecentLogsHandler(logging.Handler):
    """Guarda en memoria los últimos registros de log (los muestra el dashboard).

    No depende del disco, así que funciona igual en local, en Docker y en Render.
    """

    def __init__(self, capacity: int = 500) -> None:
        """Crea el buffer circular.

        Args:
            capacity: Número máximo de registros que se conservan.
        """
        super().__init__()
        self.records: deque[dict] = deque(maxlen=capacity)

    def emit(self, record: logging.LogRecord) -> None:
        """Añade un registro al buffer."""
        try:
            self.records.append(
                {
                    "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="seconds"),
                    "level": record.levelname,
                    "logger": record.name,
                    "message": record.getMessage(),
                }
            )
        except Exception:  # noqa: BLE001 - un fallo de logging nunca debe romper la app
            self.handleError(record)


RECENT_LOGS = RecentLogsHandler()
_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


def recent_logs(limit: int = 100, level: str = "INFO") -> list[dict]:
    """Últimos registros de log, del más reciente al más antiguo.

    Args:
        limit: Número máximo de registros.
        level: Nivel mínimo (``INFO``, ``WARNING``, ``ERROR``...).

    Returns:
        Lista de registros (``time``, ``level``, ``logger``, ``message``).
    """
    minimum = _LEVELS.get(level.upper(), 20)
    matching = [r for r in reversed(RECENT_LOGS.records) if _LEVELS.get(r["level"], 0) >= minimum]
    return matching[:limit]


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Configura el logger raíz: consola, buffer en memoria y, opcionalmente, fichero rotativo.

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
    root.addHandler(RECENT_LOGS)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "my_assistant.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    _configured = True
