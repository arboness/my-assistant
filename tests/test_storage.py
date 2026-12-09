from datetime import UTC, datetime, timedelta

import pytest

from my_assistant.storage import ActionExpiredError, Repository


class _Clock:
    """Reloj manual para probar la caducidad."""

    def __init__(self):
        self.now = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)

    def __call__(self):
        return self.now

    def advance(self, **kwargs):
        self.now += timedelta(**kwargs)


def _log(repo, text="manda un whatsapp a juan", intent="send_whatsapp", **kw):
    data = dict(
        text=text, sklearn_intent=intent, sklearn_confidence=0.9, intent=intent,
        intent_source="sklearn", provider="mock", fallback=False, latency_ms=3.2,
    )
    data.update(kw)
    return repo.log_interaction(**data)


@pytest.fixture()
def clock():
    return _Clock()


@pytest.fixture()
def repo(tmp_path, clock):
    r = Repository(tmp_path / "db" / "app.db", clock=clock)
    yield r
    r.close()


def test_creates_db_file_and_logs_interactions(repo, tmp_path):
    assert (tmp_path / "db" / "app.db").exists()
    first = _log(repo, fallback=True)
    second = _log(repo, text="qué tiempo hace", intent="other")
    rows = repo.list_interactions()
    assert [r["id"] for r in rows] == [second, first]
    assert rows[1]["fallback"] is True
    assert rows[0]["intent"] == "other"


def test_action_lifecycle_confirm(repo):
    iid = _log(repo)
    aid = repo.create_action(intent="send_whatsapp", fields={"to": "juan"}, ttl=timedelta(minutes=30),
                             interaction_id=iid)
    assert repo.get_action(aid)["status"] == "pending"
    action = repo.resolve_action(aid, confirmed=True)
    assert action["status"] == "confirmed"
    assert action["fields"] == {"to": "juan"}
    with pytest.raises(KeyError):
        repo.resolve_action(aid, confirmed=True)


def test_action_cancel(repo):
    aid = repo.create_action(intent="send_email", fields={}, ttl=timedelta(minutes=30))
    assert repo.resolve_action(aid, confirmed=False)["status"] == "cancelled"


def test_unknown_action_raises_keyerror(repo):
    with pytest.raises(KeyError):
        repo.resolve_action("no-existe", confirmed=True)
    assert repo.get_action("no-existe") is None


def test_expired_action_is_marked_and_rejected(repo, clock):
    aid = repo.create_action(intent="send_email", fields={}, ttl=timedelta(minutes=30))
    clock.advance(minutes=31)
    with pytest.raises(ActionExpiredError):
        repo.resolve_action(aid, confirmed=True)
    # el estado expired persiste (no se deshace al lanzar la excepción)
    assert repo.get_action(aid)["status"] == "expired"
    with pytest.raises(KeyError):
        repo.resolve_action(aid, confirmed=True)


def test_expire_pending_and_filter_by_status(repo, clock):
    old = repo.create_action(intent="send_email", fields={}, ttl=timedelta(minutes=5))
    clock.advance(minutes=10)
    new = repo.create_action(intent="create_event", fields={}, ttl=timedelta(minutes=30))
    assert repo.expire_pending() == 1
    assert [a["id"] for a in repo.list_actions(status="expired")] == [old]
    assert [a["id"] for a in repo.list_actions(status="pending")] == [new]
    assert [a["id"] for a in repo.list_actions()] == [new, old]


def test_labeled_examples_only_confirmed(repo):
    ok = repo.create_action(intent="send_whatsapp", fields={}, ttl=timedelta(minutes=30),
                            interaction_id=_log(repo, text="un wasa a juan"))
    no = repo.create_action(intent="send_email", fields={}, ttl=timedelta(minutes=30),
                            interaction_id=_log(repo, text="correo a ana", intent="send_email"))
    repo.resolve_action(ok, confirmed=True)
    repo.resolve_action(no, confirmed=False)
    examples = repo.labeled_examples()
    assert [(e["text"], e["label"]) for e in examples] == [("un wasa a juan", "send_whatsapp")]


def test_data_survives_reopening(tmp_path, clock):
    path = tmp_path / "app.db"
    r1 = Repository(path, clock=clock)
    aid = r1.create_action(intent="send_email", fields={"to": "ana"}, ttl=timedelta(minutes=30))
    r1.close()
    r2 = Repository(path, clock=clock)
    assert r2.resolve_action(aid, confirmed=True)["fields"] == {"to": "ana"}
    r2.close()


def test_record_execution_and_migration_of_old_db(tmp_path):
    import sqlite3

    # base de datos con el esquema del día 1 (sin columnas de ejecución)
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE actions (id TEXT PRIMARY KEY, interaction_id INTEGER, intent TEXT NOT NULL, fields TEXT NOT NULL,"
        " status TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL, resolved_at TEXT);"
        "INSERT INTO actions VALUES ('old', NULL, 'send_email', '{}', 'confirmed', '2026-12-01', '2026-12-01', NULL);"
    )
    conn.commit()
    conn.close()

    repo = Repository(path)
    assert repo.get_action("old")["execution"] is None
    repo.record_execution("old", {"status": "sent", "message": "ok", "links": []})
    action = repo.get_action("old")
    assert action["execution_status"] == "sent"
    assert action["execution"]["message"] == "ok"
    repo.close()


def test_stats_aggregates(repo, clock):
    _log(repo, intent="send_email", latency_ms=10)
    _log(repo, intent="send_whatsapp", intent_source="groq", sklearn_intent="send_email", latency_ms=30)
    _log(repo, intent="other", intent_source="sklearn", provider="groq", fallback=True, latency_ms=20)
    ok = repo.create_action(intent="send_email", fields={}, ttl=timedelta(minutes=30))
    repo.create_action(intent="send_email", fields={}, ttl=timedelta(minutes=30))
    repo.resolve_action(ok, confirmed=True)
    repo.record_execution(ok, {"status": "simulated"})

    s = repo.stats(days=7)
    i, a = s["interactions"], s["actions"]
    assert i["total"] == 3
    assert i["by_source"] == {"sklearn": 2, "groq": 1}
    assert i["fallback"] == 1 and i["fallback_rate"] == round(1 / 3, 4)
    assert i["disagreements"] == 1 and i["disagreement_rate"] == 1.0
    assert i["latency_ms"]["p50"] == 20.0 and i["latency_ms"]["p95"] == 30.0
    assert i["per_day"][-1] == {"day": "2026-12-06", "count": 3}
    assert len(i["per_day"]) == 7
    assert a["by_status"] == {"confirmed": 1, "pending": 1}
    assert a["by_execution"] == {"simulated": 1}
    assert a["confirmation_rate"] == 1.0


def test_stats_empty(repo):
    s = repo.stats()
    assert s["interactions"]["total"] == 0
    assert s["interactions"]["latency_ms"] == {"p50": 0.0, "p95": 0.0}
    assert s["actions"]["confirmation_rate"] == 0.0
