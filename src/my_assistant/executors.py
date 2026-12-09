"""Ejecución de las acciones confirmadas por el usuario.

Cada tarea tiene un ejecutor intercambiable (mismo patrón que el cliente de IA):

| Tarea | Modo ``live`` | Modo ``dry_run`` (por defecto; tests y CI) |
| --- | --- | --- |
| Correo | Envío por SMTP (p. ej. Gmail con contraseña de aplicación) | No envía; ofrece un enlace ``mailto:`` |
| Evento | Fichero ``.ics`` + enlace «Añadir a Google Calendar» | Igual (no hay envío: lo añade el usuario) |
| WhatsApp | Enlace ``wa.me`` con el mensaje ya escrito | Igual (el usuario pulsa enviar en WhatsApp) |

El calendario y WhatsApp no necesitan credenciales: generan enlaces que el usuario abre. Solo el
correo se envía de verdad, y únicamente con ``EXECUTION_MODE=live`` y las credenciales SMTP.
"""

from __future__ import annotations

import logging
import smtplib
import ssl
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from email.headerregistry import Address
from email.message import EmailMessage
from typing import Protocol
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

from my_assistant.labels import CREATE_EVENT, SEND_EMAIL, SEND_WHATSAPP

logger = logging.getLogger(__name__)

SENT = "sent"  # la acción se ha realizado (correo enviado)
READY = "ready"  # se han generado enlaces para que el usuario la complete
SIMULATED = "simulated"  # modo dry_run: no se ha enviado nada
FAILED = "failed"  # error al ejecutar


@dataclass
class ExecutionResult:
    """Resultado de ejecutar una acción.

    Attributes:
        status: ``sent``, ``ready``, ``simulated`` o ``failed``.
        message: Texto para el usuario.
        links: Enlaces para completar la acción (``{"label", "url"}``).
    """

    status: str
    message: str
    links: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convierte el resultado en un diccionario serializable a JSON."""
        return asdict(self)


class Executor(Protocol):
    """Interfaz común de los ejecutores."""

    def execute(self, action_id: str, fields: dict[str, str]) -> ExecutionResult:
        """Ejecuta la acción con sus campos ya validados."""
        ...


# --------------------------------------------------------------------------- correo
class EmailExecutor:
    """Envía correos por SMTP (STARTTLS en el puerto 587, SSL en el 465)."""

    def __init__(
        self,
        *,
        host: str = "smtp.gmail.com",
        port: int = 587,
        user: str = "",
        password: str = "",
        sender: str = "",
        live: bool = False,
        timeout: float = 20.0,
        smtp_factory: Callable[..., smtplib.SMTP] | None = None,
    ) -> None:
        """Crea el ejecutor.

        Args:
            host: Servidor SMTP.
            port: Puerto (587 STARTTLS, 465 SSL).
            user: Usuario SMTP (normalmente la dirección de correo).
            password: Contraseña (en Gmail, una contraseña de aplicación).
            sender: Remitente; por defecto ``user``.
            live: ``True`` para enviar de verdad; ``False`` simula (dry_run).
            timeout: Segundos máximos de la conexión SMTP.
            smtp_factory: Constructor de la conexión (inyectable en tests).
        """
        self.host, self.port, self.user, self.password = host, port, user, password
        self.sender = sender or user
        self.live = live
        self.timeout = timeout
        self.smtp_factory = smtp_factory or (smtplib.SMTP_SSL if port == 465 else smtplib.SMTP)

    @property
    def configured(self) -> bool:
        """``True`` si hay servidor, usuario y contraseña SMTP."""
        return bool(self.host and self.user and self.password)

    def build_message(self, fields: dict[str, str]) -> EmailMessage:
        """Construye el correo a partir de los campos validados.

        Args:
            fields: ``to``, ``to_name``, ``subject`` y ``body``.

        Returns:
            El mensaje listo para enviar.
        """
        msg = EmailMessage()
        msg["From"] = self.sender or "my-assistant@localhost"
        # Address codifica bien nombres con tildes, comas o comillas
        msg["To"] = Address(display_name=fields.get("to_name", ""), addr_spec=fields["to"])
        msg["Subject"] = fields.get("subject") or "(sin asunto)"
        msg.set_content(fields.get("body") or "")
        return msg

    @staticmethod
    def mailto_link(fields: dict[str, str]) -> str:
        """Enlace ``mailto:`` que abre el correo ya redactado en el cliente del usuario."""
        query = urlencode({"subject": fields.get("subject", ""), "body": fields.get("body", "")}, quote_via=quote)
        return f"mailto:{fields['to']}?{query}"

    def execute(self, action_id: str, fields: dict[str, str]) -> ExecutionResult:
        """Envía el correo (modo live) o lo simula ofreciendo un enlace ``mailto:``.

        Args:
            action_id: Identificador de la acción (para los logs).
            fields: Campos validados del correo.

        Returns:
            ``sent``, ``simulated`` o ``failed``.
        """
        to = fields["to"]
        mailto = [{"label": "Abrir en mi correo", "url": self.mailto_link(fields)}]
        if not self.live or not self.configured:
            reason = "EXECUTION_MODE=dry_run" if not self.live else "faltan las credenciales SMTP"
            logger.info("Correo %s SIMULADO para %s (%s)", action_id, to, reason)
            return ExecutionResult(SIMULATED, f"Simulado: no se ha enviado el correo a {to} ({reason}).", mailto)
        msg = self.build_message(fields)
        try:
            with self.smtp_factory(self.host, self.port, timeout=self.timeout) as smtp:
                if self.port != 465:
                    smtp.starttls(context=ssl.create_default_context())
                smtp.login(self.user, self.password)
                smtp.send_message(msg)
        except (smtplib.SMTPException, OSError) as exc:
            # No se registra el mensaje de la excepción completo: puede incluir respuestas del servidor
            logger.warning("Correo %s FALLÓ para %s: %s", action_id, to, type(exc).__name__)
            return ExecutionResult(FAILED, f"No se pudo enviar el correo a {to} ({type(exc).__name__}).", mailto)
        logger.info("Correo %s ENVIADO a %s", action_id, to)
        return ExecutionResult(SENT, f"Correo enviado a {to}.")


# --------------------------------------------------------------------------- calendario
def _ics_escape(text: str) -> str:
    """Escapa texto para iCalendar (RFC 5545 §3.3.11)."""
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _ics_fold(line: str) -> str:
    """Pliega una línea a 75 octetos como pide RFC 5545 §3.1."""
    out, current = [], ""
    for ch in line:
        if len((current + ch).encode("utf-8")) > 75:
            out.append(current)
            current = " " + ch
        else:
            current += ch
    out.append(current)
    return "\r\n".join(out)


def _event_bounds(
    fields: dict[str, str], tz: str, duration: timedelta
) -> tuple[datetime, datetime] | tuple[date, date]:
    """Inicio y fin del evento: ``datetime`` con zona si hay hora, ``date`` si es de día completo."""
    day = date.fromisoformat(fields["date"])
    if not fields.get("time"):
        return day, day + timedelta(days=1)
    hour, minute = (int(x) for x in fields["time"].split(":"))
    start = datetime(day.year, day.month, day.day, hour, minute, tzinfo=ZoneInfo(tz))
    return start, start + duration


def build_ics(uid: str, fields: dict[str, str], tz: str, duration: timedelta, now: datetime | None = None) -> str:
    """Genera un fichero iCalendar (.ics) con un evento.

    Las horas se escriben en UTC (sufijo ``Z``), así cualquier calendario las interpreta igual.

    Args:
        uid: Identificador único del evento.
        fields: ``title``, ``date`` (ISO) y ``time`` (``HH:MM`` o vacío = día completo).
        tz: Zona horaria en la que el usuario dio la hora.
        duration: Duración de los eventos con hora.
        now: Marca de tiempo ``DTSTAMP`` (inyectable en tests).

    Returns:
        El contenido del ``.ics`` con saltos de línea CRLF.
    """
    start, end = _event_bounds(fields, tz, duration)
    if isinstance(start, datetime):
        fmt = lambda d: d.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")  # noqa: E731
        dtstart, dtend = f"DTSTART:{fmt(start)}", f"DTEND:{fmt(end)}"
    else:
        dtstart, dtend = f"DTSTART;VALUE=DATE:{start:%Y%m%d}", f"DTEND;VALUE=DATE:{end:%Y%m%d}"
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//my-assistant//ES",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uid}@my-assistant",
        f"DTSTAMP:{stamp}",
        dtstart,
        dtend,
        f"SUMMARY:{_ics_escape(fields.get('title') or 'Evento')}",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return "\r\n".join(_ics_fold(line) for line in lines) + "\r\n"


def google_calendar_link(fields: dict[str, str], tz: str, duration: timedelta) -> str:
    """Enlace que abre Google Calendar con el evento ya relleno (el usuario pulsa «Guardar»).

    Args:
        fields: ``title``, ``date`` y ``time``.
        tz: Zona horaria de la hora indicada.
        duration: Duración de los eventos con hora.

    Returns:
        URL de ``calendar.google.com``.
    """
    start, end = _event_bounds(fields, tz, duration)
    if isinstance(start, datetime):
        dates = f"{start:%Y%m%dT%H%M%S}/{end:%Y%m%dT%H%M%S}"
    else:
        dates = f"{start:%Y%m%d}/{end:%Y%m%d}"
    query = urlencode({"action": "TEMPLATE", "text": fields.get("title") or "Evento", "dates": dates, "ctz": tz})
    return f"https://calendar.google.com/calendar/render?{query}"


class CalendarExecutor:
    """Prepara el evento como ``.ics`` descargable y enlace de Google Calendar."""

    def __init__(self, timezone: str = "Europe/Madrid", duration_minutes: int = 60) -> None:
        """Crea el ejecutor.

        Args:
            timezone: Zona horaria del usuario.
            duration_minutes: Duración de los eventos con hora.
        """
        self.timezone = timezone
        self.duration = timedelta(minutes=duration_minutes)

    def execute(self, action_id: str, fields: dict[str, str]) -> ExecutionResult:
        """Devuelve los enlaces para añadir el evento al calendario.

        Args:
            action_id: Identificador de la acción (el ``.ics`` se sirve en ``/api/actions/{id}/calendar.ics``).
            fields: Campos validados del evento.

        Returns:
            Resultado ``ready`` con los enlaces.
        """
        links = [
            {"label": "Añadir a Google Calendar", "url": google_calendar_link(fields, self.timezone, self.duration)},
            {"label": "Descargar .ics", "url": f"/api/actions/{action_id}/calendar.ics"},
        ]
        logger.info("Evento %s listo: %s %s %s", action_id, fields.get("title"), fields.get("date"), fields.get("time"))
        title = fields.get("title") or "Evento"
        return ExecutionResult(READY, f"Evento «{title}» listo: añádelo a tu calendario.", links)

    def ics(self, action_id: str, fields: dict[str, str]) -> str:
        """Contenido del ``.ics`` de una acción."""
        return build_ics(action_id, fields, self.timezone, self.duration)


# --------------------------------------------------------------------------- WhatsApp
def whatsapp_link(phone: str, message: str) -> str:
    """Enlace ``wa.me`` con el mensaje ya escrito.

    Args:
        phone: Teléfono en dígitos con prefijo; vacío para que WhatsApp deje elegir el contacto.
        message: Texto del mensaje.

    Returns:
        URL de ``wa.me``.
    """
    return f"https://wa.me/{phone}?text={quote(message)}"


class WhatsAppExecutor:
    """Prepara el WhatsApp como enlace ``wa.me`` (WhatsApp Web o la app del móvil)."""

    def execute(self, action_id: str, fields: dict[str, str]) -> ExecutionResult:
        """Devuelve el enlace para enviar el WhatsApp.

        Args:
            action_id: Identificador de la acción (para los logs).
            fields: ``to``, ``phone`` y ``message`` validados.

        Returns:
            Resultado ``ready`` con el enlace.
        """
        who = fields.get("to") or "el contacto que elijas"
        link = whatsapp_link(fields.get("phone", ""), fields["message"])
        logger.info("WhatsApp %s listo para %s", action_id, who)
        return ExecutionResult(
            READY, f"WhatsApp para {who} listo: ábrelo y pulsa enviar.", [{"label": "Abrir WhatsApp", "url": link}]
        )


# --------------------------------------------------------------------------- despacho
class Executors:
    """Elige el ejecutor de cada tarea y convierte cualquier error inesperado en ``failed``."""

    def __init__(self, email: EmailExecutor, calendar: CalendarExecutor, whatsapp: WhatsAppExecutor) -> None:
        """Crea el despachador con un ejecutor por tarea."""
        self.email, self.calendar, self.whatsapp = email, calendar, whatsapp
        self._by_intent: dict[str, Executor] = {SEND_EMAIL: email, CREATE_EVENT: calendar, SEND_WHATSAPP: whatsapp}

    @classmethod
    def dry_run(cls, timezone: str = "Europe/Madrid") -> Executors:
        """Ejecutores sin envíos reales (por defecto en tests y CI)."""
        return cls(EmailExecutor(live=False), CalendarExecutor(timezone), WhatsAppExecutor())

    @property
    def mode(self) -> str:
        """``live`` si el correo se envía de verdad, ``dry_run`` si no."""
        return "live" if self.email.live and self.email.configured else "dry_run"

    def execute(self, intent: str, action_id: str, fields: dict[str, str]) -> ExecutionResult:
        """Ejecuta una acción confirmada.

        Args:
            intent: Tarea de la acción.
            action_id: Identificador de la acción.
            fields: Campos validados.

        Returns:
            El resultado; nunca lanza excepciones.
        """
        executor = self._by_intent.get(intent)
        if executor is None:
            return ExecutionResult(FAILED, f"No hay ejecutor para la tarea {intent}.")
        try:
            return executor.execute(action_id, fields)
        except Exception as exc:  # noqa: BLE001 - un fallo al ejecutar no debe tumbar la API
            logger.exception("Error ejecutando %s %s", intent, action_id)
            return ExecutionResult(FAILED, f"Error inesperado al ejecutar la acción ({type(exc).__name__}).")
