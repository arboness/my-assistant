"""Orquestación: sklearn + borde IA -> propuesta validada para confirmar.

Flujo de cada mensaje:

1. El modelo sklearn predice la tarea (siempre; queda registrada en la respuesta y en los logs).
2. El cliente de IA analiza el mensaje:
   * con Groq, **el LLM clasifica la tarea** y extrae sus campos;
   * con el mock, o si el LLM falla, se usa la tarea de sklearn y los campos por regex.
3. Los campos se validan y normalizan (``assistant.fields``): fechas y horas en ISO,
   destinatarios resueltos con la agenda, campos obligatorios que faltan y avisos.
4. Cada mensaje queda registrado en SQLite (``interactions``) para la monitorización.
5. Si la tarea es accionable se guarda una acción pendiente de confirmar (``actions``), que
   caduca pasado un tiempo. El usuario puede corregir los campos antes de confirmar.
6. Al confirmar, la acción se ejecuta (``executors``): correo por SMTP (o simulado en dry_run),
   evento como .ics + enlace de Google Calendar y WhatsApp como enlace ``wa.me``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from my_assistant.ai.client import AIClient
from my_assistant.assistant.fields import prepare_fields
from my_assistant.contacts import ContactBook
from my_assistant.executors import Executors
from my_assistant.labels import ACTIONABLE, CREATE_EVENT, LABEL_DESCRIPTIONS, SEND_EMAIL, SEND_WHATSAPP
from my_assistant.model.predict import IntentClassifier
from my_assistant.storage import Repository

logger = logging.getLogger(__name__)

FALLBACK_REPLY = (
    "Por ahora solo puedo ayudarte con tres tareas: enviar correos, añadir eventos al "
    "calendario y mandar WhatsApps. ¿Qué quieres hacer?"
)
_WEEKDAY_NAMES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


class MissingFieldsError(ValueError):
    """Se intentó confirmar una acción a la que le faltan campos obligatorios."""

    def __init__(self, missing: list[str], warnings: list[str] | None = None) -> None:
        """Guarda los campos que faltan y los avisos de validación."""
        super().__init__(f"Faltan campos obligatorios: {', '.join(missing)}")
        self.missing = missing
        self.warnings = warnings or []


@dataclass
class AssistantReply:
    """Respuesta del asistente a un mensaje.

    Attributes:
        reply: Texto para mostrar al usuario.
        intent: Tarea final (la decidida por el LLM, o por sklearn si no hay LLM).
        intent_label: Nombre legible de la tarea final.
        intent_source: Quién decidió la tarea: ``groq`` o ``sklearn``.
        sklearn_intent: Tarea predicha por el modelo sklearn.
        sklearn_confidence: Confianza de sklearn en su predicción.
        needs_confirmation: ``True`` si hay una acción pendiente de confirmar.
        fields: Campos validados y normalizados (destinatario, fecha ISO...).
        missing: Campos obligatorios que faltan; hay que rellenarlos antes de confirmar.
        warnings: Avisos de validación para el usuario.
        action_id: Identificador de la acción pendiente (``None`` si no la hay).
        provider: Proveedor de IA configurado (``mock`` o ``groq``).
    """

    reply: str
    intent: str
    intent_label: str
    intent_source: str
    sklearn_intent: str
    sklearn_confidence: float
    needs_confirmation: bool
    fields: dict[str, str] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    action_id: str | None = None
    provider: str = "mock"

    def to_dict(self) -> dict:
        """Convierte la respuesta en un diccionario serializable a JSON."""
        return asdict(self)


def _human_date(iso: str) -> str:
    """«2026-12-10» → «jueves 10/12/2026» (o el texto tal cual si no es ISO)."""
    try:
        d = date.fromisoformat(iso)
    except ValueError:
        return iso
    return f"{_WEEKDAY_NAMES[d.weekday()]} {d:%d/%m/%Y}"


def _summary(intent: str, f: dict[str, str]) -> str:
    """Redacta la frase de confirmación que verá el usuario.

    Args:
        intent: Etiqueta de la tarea.
        f: Campos validados.

    Returns:
        Texto con la propuesta y la pregunta «¿Lo confirmas?».
    """

    def v(key: str, default: str = "(sin especificar)") -> str:
        """Devuelve el campo ``key`` o ``default`` si está vacío."""
        return f.get(key) or default

    if intent == SEND_EMAIL:
        to = f"{f['to_name']} <{f['to']}>" if f.get("to_name") and f.get("to") else v("to", v("to_name"))
        return f"Voy a enviar un correo a {to} con asunto «{v('subject')}». ¿Lo confirmas?"
    if intent == CREATE_EVENT:
        when = _human_date(f["date"]) if f.get("date") else "fecha sin especificar"
        when += f" a las {f['time']}" if f.get("time") else " (todo el día)"
        return f"Voy a añadir «{v('title', 'Evento')}» al calendario: {when}. ¿Lo confirmas?"
    if intent == SEND_WHATSAPP:
        return f"Voy a mandar un WhatsApp a {v('to')}: «{v('message')}». ¿Lo confirmas?"
    return FALLBACK_REPLY


class AssistantService:
    """Une sklearn, el cliente de IA y la validación de campos, y persiste interacciones y acciones."""

    def __init__(
        self,
        classifier: IntentClassifier,
        ai_client: AIClient,
        repository: Repository | None = None,
        pending_ttl: timedelta = timedelta(minutes=30),
        contacts: ContactBook | None = None,
        timezone: str = "Europe/Madrid",
        today: Callable[[], date] | None = None,
        executors: Executors | None = None,
    ) -> None:
        """Crea el servicio.

        Args:
            classifier: Clasificador de intención sklearn.
            ai_client: Cliente de IA; si es un LLM, clasifica cada mensaje y extrae los campos.
            repository: Repositorio SQLite; si es ``None`` se usa una base de datos en memoria.
            pending_ttl: Tiempo durante el que una acción pendiente se puede confirmar.
            contacts: Agenda para resolver destinatarios; vacía si es ``None``.
            timezone: Zona horaria del usuario (para saber qué día es «hoy»).
            today: Función que devuelve la fecha de hoy (inyectable en tests).
            executors: Ejecutores de las acciones; por defecto, en modo dry_run (sin envíos).
        """
        self.classifier = classifier
        self.ai_client = ai_client
        self.repository = repository or Repository(":memory:")
        self.pending_ttl = pending_ttl
        self.contacts = contacts or ContactBook()
        self.timezone = timezone
        self._today = today or (lambda: datetime.now(ZoneInfo(timezone)).date())
        self.executors = executors or Executors.dry_run(timezone)

    # ------------------------------------------------------------------ análisis
    def analyze(self, text: str) -> tuple[AssistantReply, int]:
        """Decide la tarea, extrae y valida sus campos y registra la interacción (sin crear acción).

        Args:
            text: Mensaje del usuario.

        Returns:
            La respuesta (sin ``action_id``) y el id de la interacción registrada.
        """
        start = time.perf_counter()
        pred = self.classifier.predict(text)
        analysis = self.ai_client.analyze(text, pred.label)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Tarea=%s (decide %s) | sklearn=%s conf=%.3f | texto=%r",
            analysis.intent, analysis.source, pred.label, pred.confidence, text,
        )
        if analysis.source != "sklearn" and analysis.intent != pred.label:
            logger.info("Discrepancia: %s eligió %s y sklearn %s", analysis.source, analysis.intent, pred.label)

        reply = AssistantReply(
            reply=FALLBACK_REPLY,
            intent=analysis.intent,
            intent_label=LABEL_DESCRIPTIONS[analysis.intent],
            intent_source=analysis.source,
            sklearn_intent=pred.label,
            sklearn_confidence=pred.confidence,
            needs_confirmation=False,
            provider=self.ai_client.name,
        )
        if analysis.intent in ACTIONABLE:
            prepared = prepare_fields(analysis.intent, analysis.fields, self.contacts, self._today())
            reply.reply = _summary(analysis.intent, prepared.fields)
            reply.fields, reply.missing, reply.warnings = prepared.fields, prepared.missing, prepared.warnings

        interaction_id = self.repository.log_interaction(
            text=text,
            sklearn_intent=pred.label,
            sklearn_confidence=pred.confidence,
            intent=analysis.intent,
            intent_source=analysis.source,
            provider=self.ai_client.name,
            # Con un LLM configurado, que decida sklearn significa que el LLM falló.
            fallback=self.ai_client.name != "mock" and analysis.source == "sklearn",
            latency_ms=latency_ms,
        )
        return reply, interaction_id

    def handle(self, text: str) -> AssistantReply:
        """Procesa un mensaje del chat: analiza y, si la tarea es accionable, crea una acción pendiente.

        Args:
            text: Mensaje del usuario.

        Returns:
            La propuesta (con ``action_id``) si la tarea es accionable, o un mensaje de ayuda si no.
        """
        reply, interaction_id = self.analyze(text)
        if reply.intent not in ACTIONABLE:
            return reply
        reply.action_id = self.repository.create_action(
            intent=reply.intent, fields=reply.fields, ttl=self.pending_ttl, interaction_id=interaction_id
        )
        reply.needs_confirmation = True
        return reply

    # ------------------------------------------------------------------ confirmación
    def resolve(self, action_id: str, confirmed: bool, fields: dict[str, str] | None = None) -> dict:
        """Confirma (y ejecuta) o cancela una acción pendiente, opcionalmente con campos corregidos.

        Args:
            action_id: Identificador devuelto por ``handle``.
            confirmed: ``True`` para confirmar, ``False`` para cancelar.
            fields: Campos editados por el usuario en la tarjeta (se vuelven a validar).

        Returns:
            Diccionario con ``status``, ``intent``, ``fields``, ``reply`` y ``execution``
            (resultado de la ejecución, ``None`` si se canceló).

        Raises:
            MissingFieldsError: Si se confirma y faltan campos obligatorios.
            ActionExpiredError: Si la acción caducó antes de resolverse.
            KeyError: Si la acción no existe o ya se resolvió.
        """
        final_fields = None
        action = self.repository.get_action(action_id)
        if action is None or action["status"] != "pending":
            raise KeyError(action_id)
        if datetime.fromisoformat(action["expires_at"]) <= self.repository.clock():
            # Caducada: el repositorio la marca como expired y lanza ActionExpiredError
            self.repository.resolve_action(action_id, confirmed)
        if confirmed:
            source = fields if fields is not None else action["fields"]
            prepared = prepare_fields(action["intent"], source, self.contacts, self._today())
            if prepared.missing:
                raise MissingFieldsError(prepared.missing, prepared.warnings)
            final_fields = prepared.fields

        action = self.repository.resolve_action(action_id, confirmed, final_fields)
        label = LABEL_DESCRIPTIONS[action["intent"]]
        execution = None
        if confirmed:
            logger.info("Acción CONFIRMADA %s: %s", action["intent"], action["fields"])
            result = self.executors.execute(action["intent"], action_id, action["fields"])
            self.repository.record_execution(action_id, result.to_dict())
            execution = result.to_dict()
            icon = {"sent": "✅", "ready": "✅", "simulated": "🧪", "failed": "⚠️"}.get(result.status, "")
            msg = f"{icon} {result.message}"
        else:
            logger.info("Acción CANCELADA %s", action["intent"])
            msg = f"❌ Cancelado: {label}."
        return {
            "status": action["status"],
            "intent": action["intent"],
            "fields": action["fields"],
            "reply": msg,
            "execution": execution,
        }
