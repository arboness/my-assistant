"""Límite de peticiones por cliente (ventana deslizante de 60 s, en memoria).

Protege la cuota de Groq y el servicio en un despliegue público. Al ser en memoria vale para una
única instancia (el caso de Render free); con varias réplicas habría que usar Redis o similar.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable


class RateLimiter:
    """Permite como máximo ``limit`` peticiones por cliente en cada ventana de ``window`` segundos."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        """Crea el limitador.

        Args:
            limit: Peticiones permitidas por ventana; 0 o menos desactiva el límite.
            window: Tamaño de la ventana en segundos.
            clock: Reloj monótono (inyectable en tests).
        """
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> float:
        """Registra una petición del cliente ``key`` si cabe en su ventana.

        Args:
            key: Identificador del cliente (su IP).

        Returns:
            0 si la petición se permite; si no, los segundos que faltan para poder repetirla.
        """
        if self.limit <= 0:
            return 0.0
        now = self.clock()
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(0.1, hits[0] + self.window - now)
            hits.append(now)
            if len(self._hits) > 10_000:  # evita crecer sin límite con muchas IPs distintas
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return 0.0
