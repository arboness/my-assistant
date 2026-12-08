"""Agenda de contactos: convierte «mamá» o «laura» en un email o un teléfono.

La agenda real (``data/app/contacts.json``) contiene datos personales y no se versiona; el
repositorio incluye ``data/contacts.example.json`` con contactos ficticios para la demo y los tests.

Formato::

    {"contacts": [
        {"name": "Mamá", "aliases": ["mama", "madre"], "email": "mama@example.com", "phone": "+34 600 000 001"}
    ]}
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Palabras que acompañan al nombre y no forman parte de él («a mi madre», «al jefe»...)
_PREFIX_RE = re.compile(r"^(?:a |al |para )?(?:mi |mis |el |la |los |las |tu |su )?")


def normalize_name(text: str) -> str:
    """Normaliza un nombre para compararlo: minúsculas, sin tildes, sin artículos ni posesivos.

    Args:
        text: Nombre tal como lo escribe el usuario («a mi Mamá»).

    Returns:
        El nombre normalizado («mama»).
    """
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"\s+", " ", text).strip(" .,;:")
    return _PREFIX_RE.sub("", text).strip()


@dataclass(frozen=True)
class Contact:
    """Un contacto de la agenda.

    Attributes:
        name: Nombre para mostrar.
        email: Correo electrónico (vacío si no se conoce).
        phone: Teléfono en cualquier formato (vacío si no se conoce).
        aliases: Otras formas de referirse al contacto («madre», «mama»...).
    """

    name: str
    email: str = ""
    phone: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def keys(self) -> set[str]:
        """Formas normalizadas con las que se puede encontrar al contacto."""
        return {normalize_name(k) for k in (self.name, *self.aliases) if k}


class ContactBook:
    """Agenda en memoria con búsqueda tolerante a tildes, mayúsculas y artículos."""

    def __init__(self, contacts: list[Contact] | None = None) -> None:
        """Crea la agenda.

        Args:
            contacts: Contactos iniciales.
        """
        self.contacts = list(contacts or [])
        self._index: dict[str, Contact] = {}
        for c in self.contacts:
            for key in c.keys():
                self._index.setdefault(key, c)

    @classmethod
    def load(cls, path: Path, fallback: Path | None = None) -> "ContactBook":
        """Carga la agenda de un JSON; si no existe, usa ``fallback`` o una agenda vacía.

        Args:
            path: Fichero de la agenda.
            fallback: Fichero alternativo (p. ej. la agenda de ejemplo).

        Returns:
            La agenda cargada.

        Raises:
            ValueError: Si el JSON no tiene el formato esperado.
        """
        for candidate in (path, fallback):
            if candidate is not None and Path(candidate).exists():
                data = json.loads(Path(candidate).read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not isinstance(data.get("contacts"), list):
                    raise ValueError(f"{candidate}: se esperaba un objeto con la lista 'contacts'")
                contacts = [
                    Contact(
                        name=str(c["name"]),
                        email=str(c.get("email") or ""),
                        phone=str(c.get("phone") or ""),
                        aliases=tuple(str(a) for a in c.get("aliases", [])),
                    )
                    for c in data["contacts"]
                ]
                logger.info("Agenda: %d contactos de %s", len(contacts), candidate)
                return cls(contacts)
        logger.warning("No hay agenda de contactos (%s); los nombres no se resolverán", path)
        return cls()

    def find(self, name: str) -> Contact | None:
        """Busca un contacto por nombre o alias.

        Args:
            name: Nombre tal como lo escribe el usuario.

        Returns:
            El contacto o ``None`` si no está en la agenda.
        """
        key = normalize_name(name)
        if not key:
            return None
        return self._index.get(key)

    def __len__(self) -> int:
        """Número de contactos."""
        return len(self.contacts)
