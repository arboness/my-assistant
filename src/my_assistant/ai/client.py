"""Cliente de borde de IA: clasificación de la tarea y extracción de sus campos.

Contrato tipado ``AIClient``:

* ``analyze(text, fallback_intent) -> Analysis`` – decide la tarea y extrae sus campos.
  El LLM (Groq) **clasifica él mismo cada mensaje**; el mock no sabe clasificar y usa la
  tarea propuesta por sklearn (``fallback_intent``).
* ``extract(task, text) -> dict`` – solo extrae los campos de una tarea ya decidida.

Implementaciones:

* ``MockAIClient`` – reglas/regex locales, sin red (obligatorio en tests/CI).
* ``GroqAIClient`` – API de Groq (chat completions en modo JSON, modelo ``qwen/qwen3.8-27b``
                     por defecto).

El cliente de Groq se envuelve en ``FallbackAIClient``: si falla, la tarea la decide
sklearn y los campos los extrae el mock.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Protocol

from my_assistant.labels import CREATE_EVENT, LABELS, OTHER, SEND_EMAIL, SEND_WHATSAPP

logger = logging.getLogger(__name__)

TASK_FIELDS: dict[str, list[str]] = {
    SEND_EMAIL: ["to", "subject", "body"],
    CREATE_EVENT: ["title", "date", "time"],
    SEND_WHATSAPP: ["to", "message"],
}

SKLEARN_SOURCE = "sklearn"


class AIClientError(RuntimeError):
    """Error al llamar al proveedor de IA (red, autenticación, cuota o respuesta inválida)."""


@dataclass(frozen=True)
class Analysis:
    """Resultado de analizar un mensaje.

    Attributes:
        intent: Tarea decidida (``send_email``, ``create_event``, ``send_whatsapp`` u ``other``).
        fields: Campos de la tarea (vacío si ``intent`` es ``other``).
        source: Quién decidió la tarea: ``groq`` o ``sklearn`` si se usó la predicción
            del modelo local.
    """

    intent: str
    fields: dict[str, str] = field(default_factory=dict)
    source: str = SKLEARN_SOURCE


class AIClient(Protocol):
    """Interfaz común de todos los clientes de IA."""

    name: str

    def extract(self, task: str, text: str) -> dict[str, str]:
        """Extrae los campos de ``task`` a partir de la frase ``text`` del usuario.

        Args:
            task: Etiqueta de la tarea (``send_email``, ``create_event`` o ``send_whatsapp``).
            text: Frase original del usuario.

        Returns:
            Diccionario con las claves de ``TASK_FIELDS[task]`` (cadenas vacías si faltan datos)
            o un diccionario vacío si la tarea no es accionable.
        """
        ...

    def analyze(self, text: str, fallback_intent: str) -> Analysis:
        """Decide la tarea del mensaje y extrae sus campos.

        Args:
            text: Frase original del usuario.
            fallback_intent: Tarea predicha por sklearn, usada por los clientes que no clasifican.

        Returns:
            El análisis con la tarea, sus campos y quién la decidió.
        """
        ...


def _empty(task: str) -> dict[str, str]:
    """Devuelve un diccionario con los campos de ``task`` vacíos."""
    return {k: "" for k in TASK_FIELDS.get(task, [])}


def _normalize_fields(task: str, data: dict) -> dict[str, str]:
    """Deja solo las claves de ``task`` y convierte los valores en cadenas sin espacios extremos.

    Args:
        task: Etiqueta de la tarea.
        data: Campos devueltos por el modelo (pueden faltar claves o venir con ``None``).

    Returns:
        Diccionario con exactamente las claves de ``TASK_FIELDS[task]``.
    """
    data = data if isinstance(data, dict) else {}
    return {k: str(data.get(k, "") or "").strip() for k in TASK_FIELDS.get(task, [])}


# --------------------------------------------------------------------------- mock
_DATE_RE = re.compile(
    r"\b(pasado mañana|mañana|hoy|esta tarde|esta noche|este fin de semana|la semana que viene|"
    r"el próximo (?:lunes|martes|miércoles|jueves|viernes|sábado|domingo)|"
    r"(?:el )?(?:lunes|martes|miércoles|jueves|viernes|sábado|domingo)|"
    r"(?:el )?\d{1,2} de (?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|"
    r"octubre|noviembre|diciembre))\b"
)
_TIME_RE = re.compile(
    r"\b(?:a las?|sobre las?) (\d{1,2}(?::\d{2})?|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|"
    r"diez|once|doce)(?: y (?:media|cuarto))?(?: de la (?:mañana|tarde|noche))?"
)
_TO_RE = re.compile(r"\b(?:a|para) ((?:mi |el |la |el grupo de (?:la )?)?[\w.@+-]+)")
_BODY_RE = re.compile(r"\b(?:diciendo(?: que)?|que diga|que ponga|que) (.+)$")
_SUBJECT_RE = re.compile(r"\b(?:sobre|con el asunto|asunto) (.+?)(?= diciendo| que |$)")
_NOT_A_RECIPIENT = {"las", "los", "la", "el", "un", "una", "por", "ver", "qué", "que"}


def _find_recipient(text: str) -> str:
    """Busca el destinatario tras «a»/«para», descartando artículos y números.

    Args:
        text: Frase en minúsculas.

    Returns:
        El destinatario encontrado o cadena vacía.
    """
    for m in _TO_RE.finditer(text):
        candidate = m.group(1).strip()
        if candidate.split()[0] not in _NOT_A_RECIPIENT and not candidate.isdigit():
            return candidate
    return ""


class MockAIClient:
    """Extractor basado en reglas/regex. No usa red ni clasifica; es el modo de tests y CI."""

    name = "mock"

    def extract(self, task: str, text: str) -> dict[str, str]:
        """Extrae los campos de la tarea con expresiones regulares.

        Args:
            task: Etiqueta de la tarea.
            text: Frase original del usuario.

        Returns:
            Campos de la tarea (vacío si la tarea no es accionable).
        """
        t = (text or "").strip().lower()
        out = _empty(task)
        if task in (SEND_EMAIL, SEND_WHATSAPP):
            out["to"] = _find_recipient(t)
            body = _BODY_RE.search(t)
            if task == SEND_EMAIL:
                subj = _SUBJECT_RE.search(t)
                out["subject"] = subj.group(1).strip() if subj else ""
                out["body"] = body.group(1).strip() if body else ""
            else:
                out["message"] = body.group(1).strip() if body else ""
        elif task == CREATE_EVENT:
            d = _DATE_RE.search(t)
            tm = _TIME_RE.search(t)
            out["date"] = d.group(0).strip() if d else ""
            out["time"] = tm.group(0).strip() if tm else ""
            title = t
            for frag in (out["date"], out["time"]):
                if frag:
                    title = title.replace(frag, " ")
            title = re.sub(
                r"\b(añade|agrega|pon|crea|apunta|programa|recuérdame|recordarme|por favor|"
                r"un evento|una cita|en el calendario|en mi calendario|al calendario|en la agenda)\b",
                " ",
                title,
            )
            out["title"] = re.sub(r"\s+", " ", title).strip(" ,.") or "Evento"
        return out

    def analyze(self, text: str, fallback_intent: str) -> Analysis:
        """Usa la tarea de sklearn (el mock no clasifica) y extrae sus campos con regex.

        Args:
            text: Frase original del usuario.
            fallback_intent: Tarea predicha por sklearn.

        Returns:
            Análisis con ``source="sklearn"``.
        """
        return Analysis(fallback_intent, self.extract(fallback_intent, text), SKLEARN_SOURCE)


# --------------------------------------------------------------------------- LLM remotos
_EXTRACT_PROMPT = (
    "Eres un extractor de información para un asistente personal en español. "
    "Devuelve SOLO un objeto JSON válido, sin texto adicional, con exactamente estas claves: {keys}. "
    "Usa cadenas vacías si un dato no aparece. No inventes destinatarios ni fechas."
)

_ANALYZE_PROMPT = """Eres el clasificador de un asistente personal en español.
Clasifica la petición del usuario en UNA de estas tareas:
- "send_email": enviar un correo electrónico (correo, email, mail, e-mail).
- "create_event": añadir un evento, cita, reunión o recordatorio al calendario o la agenda.
- "send_whatsapp": enviar un WhatsApp o un mensaje instantáneo. Incluye variantes coloquiales
  o mal escritas como wasa, wasap, guasap, guasa, whats, whatsap, wsp, wpp, "mensaje", "escríbele".
- "other": cualquier otra cosa (preguntas, música, tiempo, luces, charla...).

Después extrae los campos de la tarea:
- send_email: "to", "subject", "body"
- create_event: "title", "date", "time"
- send_whatsapp: "to", "message"
- other: sin campos

Devuelve SOLO un objeto JSON válido, sin texto adicional, con esta forma:
{"intent": "<tarea>", "fields": {<campos>}}
Usa cadenas vacías si un dato no aparece. No inventes destinatarios, fechas ni mensajes."""


def _parse_json(content: str) -> dict:
    """Extrae y decodifica el primer objeto JSON de la respuesta de un LLM.

    Tolera texto o bloques ```json alrededor del objeto.

    Args:
        content: Texto devuelto por el modelo.

    Returns:
        El objeto JSON decodificado.

    Raises:
        AIClientError: Si no hay JSON o no es válido.
    """
    match = re.search(r"\{.*\}", content or "", re.DOTALL)
    if not match:
        raise AIClientError(f"Respuesta sin JSON: {(content or '')[:200]!r}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise AIClientError(f"JSON inválido: {exc}") from exc


def _build_messages(task: str, text: str, keys: list[str]) -> list[dict[str, str]]:
    """Construye los mensajes (system + user) para pedir la extracción en JSON.

    Args:
        task: Etiqueta de la tarea.
        text: Frase del usuario.
        keys: Claves que debe contener el JSON.

    Returns:
        Lista de mensajes en formato chat (``role``/``content``).
    """
    return [
        {"role": "system", "content": _EXTRACT_PROMPT.format(keys=", ".join(keys))},
        {"role": "user", "content": f"Tarea: {task}\nPetición: {text}"},
    ]


def _build_analyze_messages(text: str) -> list[dict[str, str]]:
    """Construye los mensajes para pedir clasificación + extracción en JSON.

    Args:
        text: Frase del usuario.

    Returns:
        Lista de mensajes en formato chat (``role``/``content``).
    """
    return [
        {"role": "system", "content": _ANALYZE_PROMPT},
        {"role": "user", "content": f"Petición: {text}"},
    ]


class _ChatJSONClient:
    """Base para clientes LLM de tipo chat que devuelven JSON.

    Las subclases solo implementan ``_complete`` (la llamada concreta al proveedor).
    """

    name = "llm"
    model = ""

    def _complete(self, messages: list[dict[str, str]]) -> str:
        """Llama al proveedor y devuelve el texto de la respuesta.

        Args:
            messages: Mensajes en formato chat.

        Returns:
            Contenido textual de la primera elección.
        """
        raise NotImplementedError

    def _ask_json(self, messages: list[dict[str, str]]) -> dict:
        """Envía los mensajes y decodifica el JSON de la respuesta.

        Args:
            messages: Mensajes en formato chat.

        Returns:
            El objeto JSON devuelto por el modelo.

        Raises:
            AIClientError: Si la llamada falla o la respuesta no es un JSON válido.
        """
        try:
            content = self._complete(messages)
        except AIClientError:
            raise
        except Exception as exc:  # errores de red, autenticación, cuota, modelo no disponible...
            raise AIClientError(f"Fallo llamando a {self.name}/{self.model}: {exc}") from exc
        return _parse_json(content)

    def extract(self, task: str, text: str) -> dict[str, str]:
        """Pide al LLM los campos de una tarea ya decidida.

        Args:
            task: Etiqueta de la tarea.
            text: Frase original del usuario.

        Returns:
            Campos de la tarea normalizados a cadenas (vacío si la tarea no es accionable).

        Raises:
            AIClientError: Si la llamada falla o la respuesta no es un JSON válido.
        """
        keys = TASK_FIELDS.get(task)
        if not keys:
            return {}
        return _normalize_fields(task, self._ask_json(_build_messages(task, text, keys)))

    def analyze(self, text: str, fallback_intent: str) -> Analysis:
        """Pide al LLM que clasifique el mensaje y extraiga sus campos en una sola llamada.

        La predicción de sklearn (``fallback_intent``) **no** se envía al modelo, para que
        clasifique de forma independiente.

        Args:
            text: Frase original del usuario.
            fallback_intent: Tarea de sklearn (no se usa aquí; la usa ``FallbackAIClient``).

        Returns:
            Análisis con la tarea decidida por el LLM y ``source`` igual al nombre del proveedor.

        Raises:
            AIClientError: Si la llamada falla, el JSON no es válido o la tarea no es conocida.
        """
        data = self._ask_json(_build_analyze_messages(text))
        intent = str(data.get("intent", "")).strip().lower()
        if intent not in LABELS:
            raise AIClientError(f"Tarea desconocida devuelta por el modelo: {intent!r}")
        fields = {} if intent == OTHER else _normalize_fields(intent, data.get("fields"))
        return Analysis(intent, fields, self.name)


class GroqAIClient(_ChatJSONClient):
    """Cliente de la API de Groq (chat completions en modo JSON)."""

    name = "groq"

    def __init__(self, api_key: str, model: str, timeout: float = 30.0, client=None) -> None:
        """Crea el cliente de Groq.

        Args:
            api_key: Clave de https://console.groq.com/keys (``GROQ_API_KEY``).
            model: Id del modelo de Groq, p. ej. ``qwen/qwen3.8-27b``.
            timeout: Tiempo máximo por petición en segundos.
            client: Cliente ya construido (inyección para tests). Si es ``None`` se crea ``groq.Groq``.

        Raises:
            AIClientError: Si no hay clave.
        """
        if not api_key:
            raise AIClientError("GROQ_API_KEY no configurada")
        self.model = model
        if client is None:
            from groq import Groq

            client = Groq(api_key=api_key, timeout=timeout, max_retries=1)
        self._client = client

    def _complete(self, messages: list[dict[str, str]]) -> str:
        """Llama a ``chat.completions.create`` de Groq forzando salida JSON.

        ``max_tokens`` es holgado porque los modelos de razonamiento (p. ej. ``openai/gpt-oss-*``)
        consumen tokens pensando antes de escribir el JSON.

        Args:
            messages: Mensajes en formato chat.

        Returns:
            Contenido textual de la respuesta.
        """
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""


class FallbackAIClient:
    """Intenta el proveedor principal y, si falla, usa el de respaldo (robustez)."""

    def __init__(self, primary: AIClient, fallback: AIClient) -> None:
        """Combina un cliente principal con uno de respaldo.

        Args:
            primary: Cliente remoto (Groq).
            fallback: Cliente que nunca falla (normalmente ``MockAIClient``).
        """
        self.primary = primary
        self.fallback = fallback
        self.name = primary.name

    def extract(self, task: str, text: str) -> dict[str, str]:
        """Extrae con el principal; ante ``AIClientError`` registra un warning y usa el respaldo.

        Args:
            task: Etiqueta de la tarea.
            text: Frase original del usuario.

        Returns:
            Campos de la tarea.
        """
        try:
            return self.primary.extract(task, text)
        except AIClientError as exc:
            logger.warning("Proveedor %s falló (%s); usando %s", self.primary.name, exc, self.fallback.name)
            return self.fallback.extract(task, text)

    def analyze(self, text: str, fallback_intent: str) -> Analysis:
        """Clasifica con el principal; si falla, usa la tarea de sklearn y el respaldo para los campos.

        Args:
            text: Frase original del usuario.
            fallback_intent: Tarea predicha por sklearn.

        Returns:
            El análisis del principal o, si falla, el del respaldo (``source="sklearn"``).
        """
        try:
            return self.primary.analyze(text, fallback_intent)
        except AIClientError as exc:
            logger.warning(
                "Proveedor %s no pudo clasificar (%s); usando sklearn + %s",
                self.primary.name, exc, self.fallback.name,
            )
            return self.fallback.analyze(text, fallback_intent)


def build_ai_client(
    provider: str,
    token: str | None = None,
    model: str = "",
    timeout: float = 30.0,
) -> AIClient:
    """Fábrica de clientes de IA según la configuración.

    Args:
        provider: ``mock`` o ``groq``.
        token: Clave de Groq (``GROQ_API_KEY``).
        model: Id del modelo de Groq.
        timeout: Tiempo máximo por petición en segundos.

    Returns:
        Un cliente que cumple ``AIClient``. Con ``groq`` sin clave devuelve ``MockAIClient``;
        con clave, devuelve ``GroqAIClient`` envuelto en ``FallbackAIClient``.

    Raises:
        ValueError: Si el proveedor no es conocido.
    """
    provider = (provider or "mock").lower()
    if provider == "mock":
        return MockAIClient()
    if provider != "groq":
        raise ValueError(f"AI_PROVIDER desconocido: {provider!r} (usa 'mock' o 'groq')")
    if not token:
        logger.warning("AI_PROVIDER=groq pero falta GROQ_API_KEY; usando mock")
        return MockAIClient()
    return FallbackAIClient(GroqAIClient(token, model, timeout), MockAIClient())
