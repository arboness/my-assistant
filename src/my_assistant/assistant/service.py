"""Orquestación: sklearn + borde IA -> propuesta para confirmar.

Flujo de cada mensaje:

1. El modelo sklearn predice la tarea (siempre; queda registrada en la respuesta y en los logs).
2. El cliente de IA analiza el mensaje:
   * con Groq, **el LLM clasifica la tarea** y extrae sus campos;
   * con el mock, o si el LLM falla, se usa la tarea de sklearn y los campos por regex.
3. Cada mensaje queda registrado en SQLite (``interactions``) para la monitorización.
4. Si la tarea es accionable se guarda una acción pendiente de confirmar (``actions``), que
   caduca pasado un tiempo. Las acciones confirmadas son frases etiquetadas por una persona.

El asistente NO ejecuta ninguna acción: solo propone la tarea y espera la confirmación
del usuario. La ejecución real (Gmail, Google Calendar, WhatsApp) llegará en el Proyecto III.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta

from my_assistant.ai.client import AIClient
from my_assistant.labels import ACTIONABLE, CREATE_EVENT, LABEL_DESCRIPTIONS, SEND_EMAIL, SEND_WHATSAPP
from my_assistant.model.predict import IntentClassifier
from my_assistant.storage import Repository

logger = logging.getLogger(__name__)

FALLBACK_REPLY = (
    "Por ahora solo puedo ayudarte con tres tareas: enviar correos, añadir eventos al "
    "calendario y mandar WhatsApps. ¿Qué quieres hacer?"
)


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
        fields: Campos extraídos (destinatario, fecha...).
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
    action_id: str | None = None
    provider: str = "mock"

    def to_dict(self) -> dict:
        """Convierte la respuesta en un diccionario serializable a JSON."""
        return asdict(self)


def _summary(intent: str, f: dict[str, str]) -> str:
    """Redacta la frase de confirmación que verá el usuario.

    Args:
        intent: Etiqueta de la tarea.
        f: Campos extraídos.

    Returns:
        Texto con la propuesta y la pregunta «¿Lo confirmas?».
    """

    def v(key: str, default: str = "(sin especificar)") -> str:
        """Devuelve el campo ``key`` o ``default`` si está vacío."""
        return f.get(key) or default

    if intent == SEND_EMAIL:
        return f"Voy a enviar un correo a {v('to')} con asunto «{v('subject')}». ¿Lo confirmas?"
    if intent == CREATE_EVENT:
        return (
            f"Voy a añadir «{v('title', 'Evento')}» al calendario "
            f"({v('date', 'fecha sin especificar')}, {v('time', 'hora sin especificar')}). ¿Lo confirmas?"
        )
    if intent == SEND_WHATSAPP:
        return f"Voy a mandar un WhatsApp a {v('to')}: «{v('message')}». ¿Lo confirmas?"
    return FALLBACK_REPLY


class AssistantService:
    """Une el clasificador sklearn y el cliente de IA, y persiste interacciones y acciones."""

    def __init__(
        self,
        classifier: IntentClassifier,
        ai_client: AIClient,
        repository: Repository | None = None,
        pending_ttl: timedelta = timedelta(minutes=30),
    ) -> None:
        """Crea el servicio.

        Args:
            classifier: Clasificador de intención sklearn.
            ai_client: Cliente de IA; si es un LLM, clasifica cada mensaje y extrae los campos.
            repository: Repositorio SQLite; si es ``None`` se usa una base de datos en memoria.
            pending_ttl: Tiempo durante el que una acción pendiente se puede confirmar.
        """
        self.classifier = classifier
        self.ai_client = ai_client
        self.repository = repository or Repository(":memory:")
        self.pending_ttl = pending_ttl

    def handle(self, text: str) -> AssistantReply:
        """Procesa un mensaje: decide la tarea, extrae los campos y crea una acción pendiente.

        Args:
            text: Mensaje del usuario.

        Returns:
            La propuesta (con ``action_id``) si la tarea es accionable, o un mensaje de ayuda si no.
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
        if analysis.intent not in ACTIONABLE:
            return reply

        action_id = self.repository.create_action(
            intent=analysis.intent, fields=analysis.fields, ttl=self.pending_ttl, interaction_id=interaction_id
        )
        reply.reply = _summary(analysis.intent, analysis.fields)
        reply.needs_confirmation = True
        reply.fields = analysis.fields
        reply.action_id = action_id
        return reply

    def resolve(self, action_id: str, confirmed: bool) -> dict:
        """Confirma o cancela una acción pendiente (sin ejecutarla todavía).

        Args:
            action_id: Identificador devuelto por ``handle``.
            confirmed: ``True`` para confirmar, ``False`` para cancelar.

        Returns:
            Diccionario con ``status`` (``confirmed``/``cancelled``), ``intent`` y ``reply``.

        Raises:
            ActionExpiredError: Si la acción caducó antes de resolverse.
            KeyError: Si la acción no existe o ya se resolvió.
        """
        action = self.repository.resolve_action(action_id, confirmed)
        label = LABEL_DESCRIPTIONS[action["intent"]]
        if confirmed:
            logger.info("Acción CONFIRMADA (simulada) %s: %s", action["intent"], action["fields"])
            msg = f"✅ Confirmado: {label}. (Simulado: la acción aún no se ejecuta.)"
        else:
            logger.info("Acción CANCELADA %s", action["intent"])
            msg = f"❌ Cancelado: {label}."
        return {"status": "confirmed" if confirmed else "cancelled", "intent": action["intent"], "reply": msg}
