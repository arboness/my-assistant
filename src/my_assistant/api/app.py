"""App web mínima (FastAPI): chat en el navegador + endpoints JSON."""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from my_assistant.ai.client import build_ai_client
from my_assistant.assistant.service import AssistantService
from my_assistant.config import Settings, get_settings
from my_assistant.logging_conf import setup_logging
from my_assistant.model.predict import IntentClassifier
from my_assistant.storage import ActionExpiredError, Repository

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    """Cuerpo de ``POST /api/chat``."""

    message: str = Field(..., min_length=1, max_length=1000)


class ConfirmRequest(BaseModel):
    """Cuerpo de ``POST /api/confirm``."""

    action_id: str
    confirmed: bool


def build_service(settings: Settings) -> AssistantService:
    """Carga el modelo sklearn, el cliente de IA y la base de datos configurados.

    Args:
        settings: Ajustes de la aplicación.

    Returns:
        El servicio del asistente listo para usar.
    """
    classifier = IntentClassifier.load(settings.model_path, settings.confidence_threshold)
    ai_client = build_ai_client(settings.ai_provider, settings.ai_token, settings.ai_model, settings.ai_timeout)
    logger.info("Proveedor IA: %s (%s)", ai_client.name, settings.ai_model or "-")
    repository = Repository(settings.db_path)
    logger.info("Base de datos: %s", settings.db_path)
    return AssistantService(
        classifier, ai_client, repository, pending_ttl=timedelta(minutes=settings.pending_ttl_minutes)
    )


def create_app(service: AssistantService | None = None, settings: Settings | None = None) -> FastAPI:
    """Crea la aplicación FastAPI.

    Args:
        service: Servicio ya construido (útil en tests). Si es ``None`` se construye con ``settings``.
        settings: Ajustes; si es ``None`` se leen del entorno.

    Returns:
        La aplicación con las rutas ``/``, ``/health``, ``/api/chat`` y ``/api/confirm``.
    """
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    svc = service or build_service(settings)

    app = FastAPI(title="My Assistant", version="0.1.0")
    app.state.service = svc
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Sirve la página del chat."""
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict:
        """Comprobación de vida; indica el proveedor de IA activo."""
        return {"status": "ok", "provider": svc.ai_client.name}

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict:
        """Clasifica el mensaje y devuelve la propuesta de tarea (con ``action_id`` si es accionable)."""
        return svc.handle(req.message).to_dict()

    @app.post("/api/confirm")
    def confirm(req: ConfirmRequest) -> dict:
        """Confirma o cancela una acción pendiente.

        Devuelve 410 si la acción caducó y 404 si no existe o ya se resolvió.
        """
        try:
            return svc.resolve(req.action_id, req.confirmed)
        except ActionExpiredError:
            raise HTTPException(status_code=410, detail="La acción ha caducado; vuelve a pedirla")
        except KeyError:
            raise HTTPException(status_code=404, detail="Acción no encontrada o ya resuelta")

    return app
