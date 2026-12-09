"""Configuración centralizada (variables de entorno + rutas del proyecto)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


def _path_env(name: str, default: Path) -> Path:
    """Lee una ruta de una variable de entorno.

    Args:
        name: Nombre de la variable.
        default: Ruta a usar si la variable no existe o está vacía.

    Returns:
        La ruta configurada o ``default``.
    """
    value = os.getenv(name)
    return Path(value) if value else default


@dataclass(frozen=True)
class Settings:
    """Ajustes de la aplicación. Cada campo se lee del entorno (``.env``) al instanciar."""

    # Datos
    raw_data_path: Path = field(
        default_factory=lambda: _path_env("RAW_DATA_PATH", PROJECT_ROOT / "data" / "raw" / "es-ES.jsonl")
    )
    processed_data_path: Path = field(
        default_factory=lambda: _path_env(
            "PROCESSED_DATA_PATH", PROJECT_ROOT / "data" / "processed" / "assistant_dataset.csv"
        )
    )
    # Modelo sklearn
    model_path: Path = field(
        default_factory=lambda: _path_env("MODEL_PATH", PROJECT_ROOT / "models" / "intent_classifier.joblib")
    )
    metrics_path: Path = field(
        default_factory=lambda: _path_env("METRICS_PATH", PROJECT_ROOT / "reports" / "metrics.json")
    )
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD") or "0.5")
    )
    # Borde IA: mock | groq
    ai_provider: str = field(default_factory=lambda: (os.getenv("AI_PROVIDER") or "mock"))
    ai_timeout: float = field(
        default_factory=lambda: float(os.getenv("AI_TIMEOUT") or "10")
    )
    # Groq
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL") or "qwen/qwen3.8-27b")
 
    # Persistencia (SQLite): interacciones y acciones pendientes de confirmar
    db_path: Path = field(
        default_factory=lambda: _path_env("DB_PATH", PROJECT_ROOT / "data" / "app" / "assistant.db")
    )
    pending_ttl_minutes: float = field(
        default_factory=lambda: float(os.getenv("PENDING_TTL_MINUTES") or "30")
    )
    # Agenda de contactos (datos personales: no se versiona) y su ejemplo versionado
    contacts_path: Path = field(
        default_factory=lambda: _path_env("CONTACTS_PATH", PROJECT_ROOT / "data" / "app" / "contacts.json")
    )
    contacts_example_path: Path = PROJECT_ROOT / "data" / "contacts.example.json"
    # Zona horaria del usuario (fechas relativas como «mañana» y eventos del calendario)
    timezone: str = field(default_factory=lambda: os.getenv("TIMEZONE") or "Europe/Madrid")

    # Ejecución de acciones: dry_run (no envía correos; obligatorio en tests/CI) | live
    execution_mode: str = field(default_factory=lambda: (os.getenv("EXECUTION_MODE") or "dry_run").lower())
    event_duration_minutes: int = field(default_factory=lambda: int(os.getenv("EVENT_DURATION_MINUTES") or "60"))
    # SMTP para enviar correos (Gmail: smtp.gmail.com:587 con contraseña de aplicación)
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST") or "smtp.gmail.com")
    smtp_port: int = field(default_factory=lambda: int(os.getenv("SMTP_PORT") or "587"))
    smtp_user: str = field(default_factory=lambda: os.getenv("SMTP_USER") or "")
    smtp_password: str = field(default_factory=lambda: os.getenv("SMTP_PASSWORD") or "", repr=False)
    smtp_from: str = field(default_factory=lambda: os.getenv("SMTP_FROM") or "")

    # Evaluación fuera de distribución (data/real/real_test.csv -> reports/real_metrics.json)
    real_test_path: Path = field(
        default_factory=lambda: _path_env("REAL_TEST_PATH", PROJECT_ROOT / "data" / "real" / "real_test.csv")
    )
    real_metrics_path: Path = field(
        default_factory=lambda: _path_env("REAL_METRICS_PATH", PROJECT_ROOT / "reports" / "real_metrics.json")
    )

    # Peticiones por minuto y cliente a los endpoints del modelo (0 = sin límite)
    rate_limit_per_minute: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MINUTE") or "30"))

    # Token para el dashboard y los datos de operación; vacío = sin protección (solo en local)
    admin_token: str = field(default_factory=lambda: os.getenv("ADMIN_TOKEN") or "", repr=False)

    # Logs
    log_level: str = field(default_factory=lambda: (os.getenv("LOG_LEVEL") or "INFO").upper())
    log_dir: Path = field(default_factory=lambda: _path_env("LOG_DIR", PROJECT_ROOT / "logs"))

    @property
    def ai_token(self) -> str | None:
        """Clave del proveedor de IA activo (``None`` para ``mock``)."""
        return {"groq": self.groq_api_key}.get(
            self.ai_provider
        )

    @property
    def ai_model(self) -> str:
        """Id del modelo del proveedor de IA activo (cadena vacía para ``mock``)."""
        return {"groq": self.groq_model}.get(
            self.ai_provider, ""
        )


def get_settings() -> Settings:
    """Construye los ajustes leyendo el entorno en este momento.

    Returns:
        Una instancia nueva de ``Settings``.
    """
    return Settings()
