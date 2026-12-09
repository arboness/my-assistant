"""Repositorio SQLite: registro de interacciones y ciclo de vida de las acciones.

Tablas:

* ``interactions``: cada mensaje recibido, con la tarea de sklearn y la final, quién decidió,
  si hubo fallback del LLM y la latencia. Alimenta la monitorización.
* ``actions``: acciones propuestas al usuario y su estado
  (``pending`` → ``confirmed`` / ``cancelled`` / ``expired``). Una acción confirmada es una
  frase etiquetada por una persona y sirve para reentrenar el modelo.

Se usa ``sqlite3`` de la biblioteca estándar. Una única conexión protegida con un lock basta
para el volumen de la app (FastAPI atiende los endpoints síncronos en varios hilos).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

PENDING = "pending"
CONFIRMED = "confirmed"
CANCELLED = "cancelled"
EXPIRED = "expired"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at         TEXT    NOT NULL,
    text               TEXT    NOT NULL,
    sklearn_intent     TEXT    NOT NULL,
    sklearn_confidence REAL    NOT NULL,
    intent             TEXT    NOT NULL,
    intent_source      TEXT    NOT NULL,
    provider           TEXT    NOT NULL,
    fallback           INTEGER NOT NULL DEFAULT 0,
    latency_ms         REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS actions (
    id             TEXT PRIMARY KEY,
    interaction_id INTEGER REFERENCES interactions(id),
    intent         TEXT NOT NULL,
    fields         TEXT NOT NULL,
    status         TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    expires_at     TEXT NOT NULL,
    resolved_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_actions_status ON actions(status);
"""

# Columnas añadidas después de la primera versión del esquema (migración sin perder datos)
_ACTION_COLUMNS = {
    "execution_status": "TEXT",
    "execution": "TEXT",
    "executed_at": "TEXT",
}


class ActionExpiredError(KeyError):
    """La acción existía pero caducó antes de que el usuario la resolviera."""


def _percentile(values: list[float], pct: float) -> float:
    """Percentil por el método del rango más cercano (0 si no hay valores)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered) + 0.5) - 1))
    return round(float(ordered[idx]), 1)


def _utcnow() -> datetime:
    """Hora actual en UTC (reloj por defecto del repositorio)."""
    return datetime.now(UTC)


class Repository:
    """Acceso a la base de datos SQLite de la app."""

    def __init__(self, db_path: Path | str = ":memory:", clock: Callable[[], datetime] = _utcnow) -> None:
        """Abre (o crea) la base de datos y su esquema.

        Args:
            db_path: Ruta del fichero ``.db`` o ``":memory:"`` (tests y modo sin disco).
            clock: Función que devuelve la hora actual en UTC (inyectable en tests).
        """
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path)
        self.clock = clock
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)
            existing = {r["name"] for r in self._conn.execute("PRAGMA table_info(actions)")}
            for name, sql_type in _ACTION_COLUMNS.items():
                if name not in existing:
                    self._conn.execute(f"ALTER TABLE actions ADD COLUMN {name} {sql_type}")

    def close(self) -> None:
        """Cierra la conexión."""
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ interacciones
    def log_interaction(
        self,
        *,
        text: str,
        sklearn_intent: str,
        sklearn_confidence: float,
        intent: str,
        intent_source: str,
        provider: str,
        fallback: bool,
        latency_ms: float,
    ) -> int:
        """Registra un mensaje procesado.

        Args:
            text: Mensaje del usuario.
            sklearn_intent: Tarea predicha por sklearn.
            sklearn_confidence: Confianza de sklearn.
            intent: Tarea final.
            intent_source: Quién decidió la tarea (``groq`` o ``sklearn``).
            provider: Proveedor de IA configurado.
            fallback: ``True`` si había un LLM configurado pero decidió sklearn porque falló.
            latency_ms: Tiempo de procesamiento del mensaje en milisegundos.

        Returns:
            El id de la interacción.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO interactions (created_at, text, sklearn_intent, sklearn_confidence, intent,"
                " intent_source, provider, fallback, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.clock().isoformat(), text, sklearn_intent, float(sklearn_confidence), intent,
                    intent_source, provider, int(fallback), float(latency_ms),
                ),
            )
            return int(cur.lastrowid)

    def list_interactions(self, limit: int = 50) -> list[dict]:
        """Devuelve las últimas interacciones, de la más reciente a la más antigua.

        Args:
            limit: Número máximo de filas.

        Returns:
            Lista de diccionarios (``fallback`` como ``bool``).
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM interactions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{**dict(r), "fallback": bool(r["fallback"])} for r in rows]

    # ------------------------------------------------------------------ acciones
    def create_action(
        self, *, intent: str, fields: dict[str, str], ttl: timedelta, interaction_id: int | None = None
    ) -> str:
        """Guarda una acción pendiente de confirmar.

        Args:
            intent: Tarea de la acción.
            fields: Campos extraídos.
            ttl: Tiempo que la acción sigue siendo confirmable.
            interaction_id: Interacción que la originó.

        Returns:
            El ``action_id`` (uuid hexadecimal).
        """
        action_id = uuid.uuid4().hex
        now = self.clock()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO actions (id, interaction_id, intent, fields, status, created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    action_id, interaction_id, intent, json.dumps(fields, ensure_ascii=False), PENDING,
                    now.isoformat(), (now + ttl).isoformat(),
                ),
            )
        return action_id

    def get_action(self, action_id: str) -> dict | None:
        """Devuelve una acción por id, o ``None`` si no existe.

        Args:
            action_id: Identificador de la acción.

        Returns:
            Diccionario con la acción (``fields`` ya decodificado) o ``None``.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
        return self._action_dict(row) if row else None

    def resolve_action(self, action_id: str, confirmed: bool, fields: dict[str, str] | None = None) -> dict:
        """Pasa una acción pendiente a ``confirmed`` o ``cancelled``.

        La actualización es atómica: una acción solo se puede resolver una vez.

        Args:
            action_id: Identificador de la acción.
            confirmed: ``True`` para confirmar, ``False`` para cancelar.
            fields: Campos corregidos por el usuario; si se dan, sustituyen a los guardados.

        Returns:
            La acción ya resuelta.

        Raises:
            ActionExpiredError: Si la acción caducó (queda marcada como ``expired``).
            KeyError: Si no existe o ya estaba resuelta.
        """
        now = self.clock()
        # El resultado se decide dentro de la transacción y se lanza fuera de ella: si se lanzara
        # dentro, el context manager de sqlite3 desharía el UPDATE a ``expired``.
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM actions WHERE id = ? AND status = ?", (action_id, PENDING)
            ).fetchone()
            if row is None:
                outcome = None
            elif datetime.fromisoformat(row["expires_at"]) <= now:
                outcome = EXPIRED
            else:
                outcome = CONFIRMED if confirmed else CANCELLED
            if outcome is not None:
                self._conn.execute(
                    "UPDATE actions SET status = ?, resolved_at = ? WHERE id = ?",
                    (outcome, now.isoformat(), action_id),
                )
                if fields is not None and outcome != EXPIRED:
                    self._conn.execute(
                        "UPDATE actions SET fields = ? WHERE id = ?",
                        (json.dumps(fields, ensure_ascii=False), action_id),
                    )
                row = self._conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
        if outcome is None:
            raise KeyError(action_id)
        if outcome == EXPIRED:
            raise ActionExpiredError(action_id)
        return self._action_dict(row)

    def record_execution(self, action_id: str, result: dict) -> None:
        """Guarda el resultado de ejecutar una acción confirmada.

        Args:
            action_id: Identificador de la acción.
            result: Resultado serializable (``status``, ``message``, ``links``).
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE actions SET execution_status = ?, execution = ?, executed_at = ? WHERE id = ?",
                (result.get("status"), json.dumps(result, ensure_ascii=False), self.clock().isoformat(), action_id),
            )

    def expire_pending(self) -> int:
        """Marca como ``expired`` todas las acciones pendientes caducadas.

        Returns:
            Número de acciones caducadas en esta llamada.
        """
        now = self.clock().isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE actions SET status = ?, resolved_at = ? WHERE status = ? AND expires_at <= ?",
                (EXPIRED, now, PENDING, now),
            )
            return cur.rowcount

    def list_actions(self, limit: int = 50, status: str | None = None) -> list[dict]:
        """Devuelve las últimas acciones, opcionalmente filtradas por estado.

        Args:
            limit: Número máximo de filas.
            status: Estado a filtrar (``pending``, ``confirmed``...) o ``None`` para todos.

        Returns:
            Lista de acciones, de la más reciente a la más antigua.
        """
        query, params = "SELECT * FROM actions", []
        if status:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._action_dict(r) for r in rows]

    def stats(self, days: int = 14) -> dict:
        """Métricas agregadas de uso para el dashboard de monitorización.

        Args:
            days: Días hacia atrás de la serie temporal de mensajes.

        Returns:
            Diccionario con totales, reparto de tareas, latencias, fallback, discrepancias
            sklearn ↔ LLM, estados de las acciones y mensajes por día.
        """
        since = (self.clock() - timedelta(days=days - 1)).date().isoformat()
        with self._lock:
            q = self._conn.execute
            total = q("SELECT COUNT(*) FROM interactions").fetchone()[0]
            by_intent = dict(q("SELECT intent, COUNT(*) FROM interactions GROUP BY intent").fetchall())
            by_source = dict(q("SELECT intent_source, COUNT(*) FROM interactions GROUP BY intent_source").fetchall())
            fallback = q("SELECT COUNT(*) FROM interactions WHERE fallback = 1").fetchone()[0]
            llm_rows = q("SELECT COUNT(*) FROM interactions WHERE intent_source != 'sklearn'").fetchone()[0]
            disagreements = q(
                "SELECT COUNT(*) FROM interactions WHERE intent_source != 'sklearn' AND intent != sklearn_intent"
            ).fetchone()[0]
            latencies = [r[0] for r in q("SELECT latency_ms FROM interactions ORDER BY id DESC LIMIT 1000")]
            per_day = dict(
                q(
                    "SELECT substr(created_at, 1, 10) AS day, COUNT(*) FROM interactions"
                    " WHERE substr(created_at, 1, 10) >= ? GROUP BY day",
                    (since,),
                ).fetchall()
            )
            by_status = dict(q("SELECT status, COUNT(*) FROM actions GROUP BY status").fetchall())
            by_execution = dict(
                q(
                    "SELECT execution_status, COUNT(*) FROM actions"
                    " WHERE execution_status IS NOT NULL GROUP BY execution_status"
                ).fetchall()
            )
        resolved = sum(by_status.get(s, 0) for s in (CONFIRMED, CANCELLED, EXPIRED))
        start = self.clock().date() - timedelta(days=days - 1)
        day_keys = [(start + timedelta(days=i)).isoformat() for i in range(days)]
        series = [{"day": d, "count": per_day.get(d, 0)} for d in day_keys]
        return {
            "interactions": {
                "total": total,
                "by_intent": by_intent,
                "by_source": by_source,
                "fallback": fallback,
                "fallback_rate": round(fallback / total, 4) if total else 0.0,
                "llm_decisions": llm_rows,
                "disagreements": disagreements,
                "disagreement_rate": round(disagreements / llm_rows, 4) if llm_rows else 0.0,
                "latency_ms": {"p50": _percentile(latencies, 50), "p95": _percentile(latencies, 95)},
                "per_day": series,
            },
            "actions": {
                "by_status": by_status,
                "by_execution": by_execution,
                "confirmation_rate": round(by_status.get(CONFIRMED, 0) / resolved, 4) if resolved else 0.0,
            },
        }

    def labeled_examples(self) -> list[dict]:
        """Frases cuya tarea confirmó una persona (para reentrenar el modelo).

        Returns:
            Lista de ``{"text", "label", "created_at"}`` de las acciones confirmadas.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT i.text AS text, a.intent AS label, a.resolved_at AS created_at"
                " FROM actions a JOIN interactions i ON i.id = a.interaction_id"
                " WHERE a.status = ? ORDER BY a.resolved_at",
                (CONFIRMED,),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _action_dict(row: sqlite3.Row) -> dict:
        """Convierte una fila de ``actions`` en diccionario con ``fields`` decodificado."""
        d = dict(row)
        d["fields"] = json.loads(d["fields"])
        d["execution"] = json.loads(d["execution"]) if d.get("execution") else None
        return d
