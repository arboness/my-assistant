"""Validación y normalización de los campos de cada tarea.

Convierte lo que extrae el LLM o el mock (texto libre) en datos que se pueden ejecutar:

* fechas en español («mañana», «el viernes», «15 de diciembre», «15/12») → ``AAAA-MM-DD``;
* horas («a las cinco», «17:30», «a las 10 de la mañana», «mediodía») → ``HH:MM``;
* destinatarios: nombre de la agenda → email (correo) o teléfono (WhatsApp);
* emails y teléfonos: validación de formato.

``prepare_fields`` devuelve además qué campos obligatorios faltan y avisos para el usuario,
que puede corregirlos en la tarjeta antes de confirmar.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta

from my_assistant.contacts import ContactBook
from my_assistant.labels import CREATE_EVENT, SEND_EMAIL, SEND_WHATSAPP

# Campos finales de cada tarea (los que ve y edita el usuario)
FINAL_FIELDS: dict[str, list[str]] = {
    SEND_EMAIL: ["to", "to_name", "subject", "body"],
    CREATE_EVENT: ["title", "date", "time"],
    SEND_WHATSAPP: ["to", "phone", "message"],
}
# Campos sin los que no se puede ejecutar la acción
REQUIRED_FIELDS: dict[str, list[str]] = {
    SEND_EMAIL: ["to"],
    CREATE_EVENT: ["title", "date"],
    SEND_WHATSAPP: ["message"],
}

_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}$", re.IGNORECASE)
_MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}
_WEEKDAYS = {"lunes": 0, "martes": 1, "miercoles": 2, "jueves": 3, "viernes": 4, "sabado": 5, "domingo": 6}
_NUMBERS = {
    "una": 1, "un": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
    "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
}


def _plain(text: str) -> str:
    """Minúsculas, sin tildes y con espacios simples."""
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- fechas
def _future(day: int, month: int, year: int | None, today: date) -> date | None:
    """Construye una fecha; sin año, elige la próxima vez que llegue ese día."""
    try:
        if year is not None:
            return date(year if year > 100 else 2000 + year, month, day)
        candidate = date(today.year, month, day)
        return candidate if candidate >= today else date(today.year + 1, month, day)
    except ValueError:
        return None


def parse_date(text: str, today: date) -> str | None:
    """Convierte una fecha en español a ``AAAA-MM-DD``.

    Reglas: un día de la semana («el viernes», «el próximo lunes») es su siguiente aparición
    después de hoy; una fecha sin año es la próxima vez que llegue ese día.

    Args:
        text: Fecha tal como la escribió el usuario.
        today: Fecha de referencia («hoy»).

    Returns:
        La fecha en ISO o ``None`` si no se reconoce.
    """
    t = _plain(text)
    if not t:
        return None
    if m := re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t):
        d = _future(int(m.group(3)), int(m.group(2)), int(m.group(1)), today)
        return d.isoformat() if d else None
    if m := re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", t):
        d = _future(int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None, today)
        return d.isoformat() if d else None
    month_names = "|".join(_MONTHS)
    if m := re.search(rf"\b(\d{{1,2}}) de ({month_names})(?: (?:de|del) (\d{{4}}))?\b", t):
        d = _future(int(m.group(1)), _MONTHS[m.group(2)], int(m.group(3)) if m.group(3) else None, today)
        return d.isoformat() if d else None
    if "pasado manana" in t:
        return (today + timedelta(days=2)).isoformat()
    # «mañana» como día, no «de la mañana» / «por la mañana»
    if re.search(r"(?<!la )\bmanana\b", t):
        return (today + timedelta(days=1)).isoformat()
    if re.search(r"\b(hoy|esta tarde|esta noche|esta manana)\b", t):
        return today.isoformat()
    if m := re.search(r"\b(?:dentro de|en) (\d{1,3}|" + "|".join(_NUMBERS) + r") dias?\b", t):
        n = int(m.group(1)) if m.group(1).isdigit() else _NUMBERS[m.group(1)]
        return (today + timedelta(days=n)).isoformat()
    if re.search(r"\b(la semana que viene|la proxima semana)\b", t):
        return (today + timedelta(days=7)).isoformat()
    if "fin de semana" in t:
        return (today + timedelta(days=(5 - today.weekday()) % 7 or 7)).isoformat()
    if m := re.search(r"\b(" + "|".join(_WEEKDAYS) + r")\b", t):
        delta = (_WEEKDAYS[m.group(1)] - today.weekday()) % 7 or 7
        return (today + timedelta(days=delta)).isoformat()
    return None


# --------------------------------------------------------------------------- horas
def parse_time(text: str) -> str | None:
    """Convierte una hora en español a ``HH:MM``.

    Sin «de la mañana/tarde/noche», las horas de 1 a 7 se interpretan como de la tarde
    («dentista a las cinco» → 17:00), que es lo habitual para citas.

    Args:
        text: Hora tal como la escribió el usuario.

    Returns:
        La hora en formato 24 h o ``None`` si no se reconoce.
    """
    t = _plain(text)
    if not t:
        return None
    if "mediodia" in t:
        return "12:00"
    if "medianoche" in t:
        return "00:00"
    hour = minute = None
    if m := re.search(r"\b(\d{1,2})[:.h](\d{2})\b", t):
        hour, minute = int(m.group(1)), int(m.group(2))
    elif m := re.search(r"\b(\d{1,2}) ?h(?:oras?)?\b", t):
        hour, minute = int(m.group(1)), 0
    else:
        words = "|".join(_NUMBERS)
        if m := re.search(rf"\b(?:a las?|sobre las?|las|la)? ?(\d{{1,2}}|{words})\b(?! de (?:{'|'.join(_MONTHS)}))", t):
            token = m.group(1)
            hour, minute = (int(token) if token.isdigit() else _NUMBERS[token]), 0
    if hour is None:
        return None
    # «HH:MM» es formato 24 h explícito (también lo que envía el <input type="time"> al editar)
    explicit = bool(re.search(r"\d{1,2}[:.h]\d{2}", t))
    if re.search(r"\bde la (tarde|noche)\b", t) and hour < 12:
        hour += 12
    elif not explicit and not re.search(r"\b(de la|por la) manana\b", t) and 1 <= hour <= 7:
        hour += 12
    if re.search(r"\by media\b", t):
        minute = 30
    elif re.search(r"\by cuarto\b", t):
        minute = 15
    elif re.search(r"\bmenos cuarto\b", t):
        hour, minute = (hour - 1) % 24, 45
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{hour:02d}:{minute:02d}"


# --------------------------------------------------------------------------- contacto
def is_email(value: str) -> bool:
    """Indica si ``value`` tiene formato de correo electrónico."""
    return bool(_EMAIL_RE.match((value or "").strip()))


def normalize_phone(value: str, default_country: str = "34") -> str | None:
    """Normaliza un teléfono a dígitos con prefijo de país (formato de ``wa.me``).

    Args:
        value: Teléfono en cualquier formato («600 11 22 33», «+34 600-112-233»).
        default_country: Prefijo que se añade a los números nacionales de 9 cifras.

    Returns:
        Solo dígitos con prefijo («34600112233») o ``None`` si no parece un teléfono.
    """
    raw = (value or "").strip()
    digits = re.sub(r"\D", "", raw)
    if raw.startswith("00"):
        digits = digits[2:]
    if len(digits) == 9:
        digits = default_country + digits
    return digits if 10 <= len(digits) <= 15 else None


# --------------------------------------------------------------------------- tareas
@dataclass
class PreparedFields:
    """Campos listos para mostrar, editar y ejecutar.

    Attributes:
        fields: Campos finales (``FINAL_FIELDS[intent]``).
        missing: Campos obligatorios que faltan o no son válidos.
        warnings: Avisos legibles para el usuario.
    """

    fields: dict[str, str]
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def prepare_fields(intent: str, raw: dict[str, str], contacts: ContactBook, today: date) -> PreparedFields:
    """Valida y normaliza los campos de una tarea.

    Es idempotente: se aplica a lo que extrae la IA y otra vez a lo que edita el usuario.

    Args:
        intent: Tarea (``send_email``, ``create_event`` o ``send_whatsapp``).
        raw: Campos extraídos o editados.
        contacts: Agenda para resolver nombres.
        today: Fecha de referencia para «mañana», «el viernes»...

    Returns:
        Los campos normalizados, los obligatorios que faltan y los avisos.
    """
    raw = {k: str(v or "").strip() for k, v in (raw or {}).items()}
    out = {k: raw.get(k, "") for k in FINAL_FIELDS.get(intent, [])}
    warnings: list[str] = []

    if intent == SEND_EMAIL:
        to = out["to"]
        if to and not is_email(to):
            contact = contacts.find(to)
            if contact and contact.email:
                out["to_name"], out["to"] = contact.name, contact.email
            else:
                out["to_name"] = out["to_name"] or to
                out["to"] = ""
                warnings.append(f"No tengo el email de «{to}»: escríbelo en «Para».")
        out["subject"] = out["subject"].replace("\n", " ").replace("\r", " ")
        if not out["subject"] and not out["body"]:
            warnings.append("El correo no tiene asunto ni mensaje.")

    elif intent == CREATE_EVENT:
        out["title"] = out["title"] or ""
        if out["date"]:
            iso = parse_date(out["date"], today)
            if iso is None:
                warnings.append(f"No entiendo la fecha «{out['date']}».")
            out["date"] = iso or ""
        if out["time"]:
            hhmm = parse_time(out["time"])
            if hhmm is None:
                warnings.append(f"No entiendo la hora «{out['time']}»; se creará como evento de día completo.")
            out["time"] = hhmm or ""
        if out["date"] and out["date"] < today.isoformat():
            warnings.append("La fecha ya ha pasado.")

    elif intent == SEND_WHATSAPP:
        to, phone = out["to"], out["phone"]
        if not phone and to:
            digits = normalize_phone(to)
            if digits:
                phone = digits
            elif (contact := contacts.find(to)) is not None:
                out["to"] = contact.name
                phone = contact.phone
        normalized = normalize_phone(phone) if phone else None
        if phone and normalized is None:
            warnings.append(f"El teléfono «{phone}» no es válido.")
        out["phone"] = normalized or ""
        if not out["phone"]:
            warnings.append(
                f"No tengo el teléfono de «{to}»: WhatsApp te dejará elegir el contacto."
                if to else "No hay destinatario: WhatsApp te dejará elegir el contacto."
            )

    missing = [k for k in REQUIRED_FIELDS.get(intent, []) if not out.get(k)]
    return PreparedFields(out, missing, warnings)
