"""Etiquetas del asistente y su mapeo desde las intenciones de MASSIVE."""

from __future__ import annotations

SEND_EMAIL = "send_email"
CREATE_EVENT = "create_event"
SEND_WHATSAPP = "send_whatsapp"
OTHER = "other"

LABELS = [SEND_EMAIL, CREATE_EVENT, SEND_WHATSAPP, OTHER]
ACTIONABLE = {SEND_EMAIL, CREATE_EVENT, SEND_WHATSAPP}

# Intenciones de MASSIVE que corresponden a nuestras tareas
INTENT_MAP: dict[str, str] = {
    "email_sendemail": SEND_EMAIL,
    "calendar_set": CREATE_EVENT,
}

LABEL_DESCRIPTIONS = {
    SEND_EMAIL: "Enviar correo",
    CREATE_EVENT: "Añadir evento al calendario",
    SEND_WHATSAPP: "Enviar WhatsApp",
    OTHER: "Fuera de alcance",
}
