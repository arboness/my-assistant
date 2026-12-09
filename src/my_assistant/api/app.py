"""App web (FastAPI): chat en el navegador + endpoints JSON."""

from __future__ import annotations

import hmac
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from my_assistant.ai.client import build_ai_client
from my_assistant.api.ratelimit import RateLimiter
from my_assistant.api.schemas import (
    AnalyzeResponse,
    ChatRequest,
    ConfirmRequest,
    PredictResponse,
    SklearnPrediction,
    TextRequest,
)
from my_assistant.assistant.service import AssistantService, MissingFieldsError
from my_assistant.config import Settings, get_settings
from my_assistant.contacts import ContactBook
from my_assistant.executors import CalendarExecutor, EmailExecutor, Executors, WhatsAppExecutor
from my_assistant.labels import ACTIONABLE, CREATE_EVENT
from my_assistant.logging_conf import recent_logs, setup_logging
from my_assistant.model.predict import IntentClassifier
from my_assistant.storage import ActionExpiredError, Repository

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
VERSION = "0.3.0"


def _read_json(path: Path) -> dict | None:
    """Lee un JSON si existe (``None`` si no existe o está corrupto)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _model_summary(metrics: dict | None, threshold: float) -> dict | None:
    """Resume ``metrics.json`` para el dashboard (métricas globales y F1 por clase)."""
    if not metrics:
        return None
    report = metrics.get("test", {}).get("report", {})
    return {
        "trained_at": metrics.get("trained_at"),
        "best_C": metrics.get("best_C"),
        "sizes": metrics.get("sizes"),
        "threshold": threshold,
        "test_accuracy": metrics.get("test", {}).get("accuracy"),
        "test_f1_macro": metrics.get("test", {}).get("f1_macro"),
        "f1_per_class": {
            k: round(v["f1-score"], 4) for k, v in report.items() if isinstance(v, dict) and k in ACTIONABLE | {"other"}
        },
    }


def build_executors(settings: Settings) -> Executors:
    """Crea los ejecutores de acciones según ``EXECUTION_MODE`` y las credenciales SMTP.

    Args:
        settings: Ajustes de la aplicación.

    Returns:
        Los ejecutores (el correo solo se envía de verdad en modo ``live`` con credenciales).
    """
    email = EmailExecutor(
        host=settings.smtp_host,
        port=settings.smtp_port,
        user=settings.smtp_user,
        password=settings.smtp_password,
        sender=settings.smtp_from,
        live=settings.execution_mode == "live",
    )
    if settings.execution_mode == "live" and not email.configured:
        logger.warning("EXECUTION_MODE=live pero faltan SMTP_USER/SMTP_PASSWORD: los correos se simularán")
    executors = Executors(
        email, CalendarExecutor(settings.timezone, settings.event_duration_minutes), WhatsAppExecutor()
    )
    logger.info("Ejecución de acciones: %s", executors.mode)
    return executors


def build_service(settings: Settings) -> AssistantService:
    """Carga el modelo sklearn, el cliente de IA, la agenda y la base de datos configurados.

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
    contacts = ContactBook.load(settings.contacts_path, fallback=settings.contacts_example_path)
    return AssistantService(
        classifier,
        ai_client,
        repository,
        pending_ttl=timedelta(minutes=settings.pending_ttl_minutes),
        contacts=contacts,
        timezone=settings.timezone,
        executors=build_executors(settings),
    )


def create_app(service: AssistantService | None = None, settings: Settings | None = None) -> FastAPI:
    """Crea la aplicación FastAPI.

    Args:
        service: Servicio ya construido (útil en tests). Si es ``None`` se construye con ``settings``.
        settings: Ajustes; si es ``None`` se leen del entorno.

    Returns:
        La aplicación con el chat (``/``), ``/health`` y los endpoints ``/api/*``.
    """
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    svc = service or build_service(settings)

    started = time.monotonic()

    def require_admin(
        authorization: str | None = Header(None), token: str | None = Query(None, include_in_schema=False)
    ) -> None:
        """Protege los datos de operación si ``ADMIN_TOKEN`` está definido (obligatorio en un despliegue público).

        Acepta ``Authorization: Bearer <token>`` o ``?token=<token>``.
        """
        if not settings.admin_token:
            return
        given = (authorization or "").removeprefix("Bearer ").strip() or (token or "")
        if not hmac.compare_digest(given.encode(), settings.admin_token.encode()):
            raise HTTPException(status_code=401, detail="Token de administración incorrecto o ausente")

    admin = [Depends(require_admin)]

    app = FastAPI(
        title="My Assistant",
        version=VERSION,
        description="Asistente que propone enviar correos, crear eventos y mandar WhatsApps (sklearn + Groq).",
    )
    app.state.service = svc
    limiter = RateLimiter(settings.rate_limit_per_minute)
    limited_paths = {"/api/chat", "/api/analyze", "/api/predict", "/api/confirm"}

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        """Devuelve 429 si un cliente supera ``RATE_LIMIT_PER_MINUTE`` en los endpoints que usan el modelo."""
        if request.method == "POST" and request.url.path in limited_paths:
            # Detrás del proxy de Render la IP real llega en X-Forwarded-For
            forwarded = request.headers.get("x-forwarded-for", "")
            client = forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")
            wait = limiter.check(client)
            if wait:
                logger.warning("Rate limit superado por %s en %s", client, request.url.path)
                return JSONResponse(
                    {"detail": "Demasiadas peticiones; espera un momento."},
                    status_code=429,
                    headers={"Retry-After": str(int(wait) + 1)},
                )
        return await call_next(request)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Sirve la página del chat."""
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard() -> FileResponse:
        """Sirve el dashboard de monitorización (los datos se piden a /api/metrics y /api/logs)."""
        return FileResponse(STATIC_DIR / "dashboard.html")

    @app.get("/health")
    def health() -> dict:
        """Comprobación de vida; indica el proveedor de IA activo."""
        return {
            "status": "ok",
            "version": VERSION,
            "provider": svc.ai_client.name,
            "execution_mode": svc.executors.mode,
            "uptime_s": round(time.monotonic() - started),
        }

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(req: TextRequest) -> PredictResponse:
        """Clasifica el texto solo con el modelo sklearn (probabilidades por clase incluidas)."""
        pred = svc.classifier.predict(req.text)
        return PredictResponse(
            label=pred.label,
            raw_label=pred.raw_label,
            confidence=round(pred.confidence, 4),
            threshold=svc.classifier.threshold,
            probabilities=svc.classifier.probabilities(req.text),
        )

    @app.post("/api/analyze", response_model=AnalyzeResponse)
    def analyze(req: TextRequest) -> AnalyzeResponse:
        """Analiza el texto (sklearn + LLM + validación de campos) sin crear ninguna acción."""
        reply, _ = svc.analyze(req.text)
        return AnalyzeResponse(
            intent=reply.intent,
            intent_label=reply.intent_label,
            intent_source=reply.intent_source,
            provider=reply.provider,
            actionable=reply.intent in ACTIONABLE,
            sklearn=SklearnPrediction(label=reply.sklearn_intent, confidence=round(reply.sklearn_confidence, 4)),
            fields=reply.fields,
            missing=reply.missing,
            warnings=reply.warnings,
        )

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict:
        """Analiza el mensaje y, si es accionable, crea una acción pendiente de confirmar."""
        return svc.handle(req.message).to_dict()

    @app.post("/api/confirm")
    def confirm(req: ConfirmRequest) -> dict:
        """Confirma (con los campos corregidos, si los hay) o cancela una acción pendiente.

        Errores: 422 si faltan campos obligatorios, 410 si la acción caducó y 404 si no existe
        o ya se resolvió.
        """
        try:
            return svc.resolve(req.action_id, req.confirmed, req.fields)
        except MissingFieldsError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "missing": exc.missing, "warnings": exc.warnings},
            ) from exc
        except ActionExpiredError as exc:
            raise HTTPException(status_code=410, detail="La acción ha caducado; vuelve a pedirla") from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Acción no encontrada o ya resuelta") from exc

    @app.get("/api/metrics", dependencies=admin)
    def metrics(days: int = Query(14, ge=1, le=90)) -> dict:
        """Métricas de operación: servicio, modelo, evaluación fuera de distribución y uso."""
        svc.repository.expire_pending()
        return {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "service": {
                "status": "ok",
                "version": VERSION,
                "provider": svc.ai_client.name,
                "ai_model": settings.ai_model or None,
                "execution_mode": svc.executors.mode,
                "uptime_s": round(time.monotonic() - started),
                "contacts": len(svc.contacts),
            },
            "model": _model_summary(_read_json(settings.metrics_path), svc.classifier.threshold),
            "real_eval": _read_json(settings.real_metrics_path),
            "usage": svc.repository.stats(days=days),
        }

    @app.get("/api/logs", dependencies=admin)
    def logs(
        limit: int = Query(100, ge=1, le=500),
        level: str = Query("INFO", pattern="^(DEBUG|INFO|WARNING|ERROR)$"),
    ) -> list[dict]:
        """Últimos registros de log de la aplicación (del más reciente al más antiguo)."""
        return recent_logs(limit=limit, level=level)

    @app.get("/api/interactions", dependencies=admin)
    def interactions(limit: int = Query(50, ge=1, le=500)) -> list[dict]:
        """Últimos mensajes procesados con la tarea de sklearn, la final y la latencia."""
        return svc.repository.list_interactions(limit=limit)

    @app.get("/api/actions", dependencies=admin)
    def actions(
        status: str | None = Query(None, pattern="^(pending|confirmed|cancelled|expired)$"),
        limit: int = Query(50, ge=1, le=500),
    ) -> list[dict]:
        """Historial de acciones (las más recientes primero), filtrable por estado."""
        svc.repository.expire_pending()
        return svc.repository.list_actions(limit=limit, status=status)

    @app.get("/api/actions/{action_id}/calendar.ics")
    def calendar_ics(action_id: str) -> Response:
        """Descarga el evento de una acción confirmada como fichero iCalendar (.ics)."""
        action = svc.repository.get_action(action_id)
        if action is None or action["intent"] != CREATE_EVENT or action["status"] != "confirmed":
            raise HTTPException(status_code=404, detail="No hay un evento confirmado con ese id")
        content = svc.executors.calendar.ics(action_id, action["fields"])
        return Response(
            content,
            media_type="text/calendar; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="evento-{action_id[:8]}.ics"'},
        )

    return app
