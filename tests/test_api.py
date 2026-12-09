from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from my_assistant.api.app import create_app
from my_assistant.config import Settings


@pytest.fixture()
def client(service, tmp_path):
    settings = Settings(log_dir=tmp_path)
    return TestClient(create_app(service=service, settings=settings))


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "My Assistant" in r.text


def test_chat_returns_confirmation_and_confirm_flow(client):
    r = client.post("/api/chat", json={"message": "manda un whatsapp a mamá diciendo que llego tarde"})
    data = r.json()
    assert data["intent"] == "send_whatsapp"
    assert data["needs_confirmation"] is True
    assert data["fields"]["to"] == "mamá"

    r = client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True})
    assert r.json()["status"] == "confirmed"
    # una acción solo se puede resolver una vez
    r = client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True})
    assert r.status_code == 404


def test_chat_out_of_scope(client):
    data = client.post("/api/chat", json={"message": "qué tiempo hace hoy"}).json()
    assert data["intent"] == "other"
    assert data["needs_confirmation"] is False


def test_chat_validates_empty_message(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422


def test_chat_with_mock_reports_sklearn_as_decider(client):
    data = client.post("/api/chat", json={"message": "manda un whatsapp a mamá"}).json()
    assert data["intent_source"] == "sklearn"
    assert data["sklearn_intent"] == data["intent"]


class _ClassifyingLLM:
    """LLM falso que siempre clasifica como WhatsApp, ignore lo que diga sklearn."""

    name = "groq"

    def extract(self, task, text):
        return {}

    def analyze(self, text, fallback_intent):
        from my_assistant.ai.client import Analysis

        return Analysis("send_whatsapp", {"to": "juan", "message": "hola"}, self.name)


def test_llm_intent_overrides_sklearn(tiny_pipeline, tmp_path):
    from my_assistant.assistant.service import AssistantService
    from my_assistant.model.predict import IntentClassifier

    service = AssistantService(IntentClassifier(tiny_pipeline, threshold=0.0), _ClassifyingLLM())
    client = TestClient(create_app(service=service, settings=Settings(log_dir=tmp_path)))
    data = client.post("/api/chat", json={"message": "envía un correo a laura"}).json()
    assert data["sklearn_intent"] == "send_email"
    assert data["intent"] == "send_whatsapp"
    assert data["intent_source"] == "groq"
    assert data["needs_confirmation"] is True


MODEL = Path(__file__).resolve().parents[1] / "models" / "intent_classifier.joblib"
CONTACTS_EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "contacts.example.json"


@pytest.mark.integration
@pytest.mark.skipif(not MODEL.exists(), reason="Modelo real no entrenado (my-assistant train)")
def test_real_model_end_to_end(tmp_path):
    """Integración: modelo sklearn real + cliente mock a través de la API."""
    settings = Settings(model_path=MODEL, ai_provider="mock", log_dir=tmp_path, db_path=tmp_path / "app.db")
    client = TestClient(create_app(settings=settings))
    cases = {
        "envía un correo a laura sobre la reunión": "send_email",
        "añade al calendario dentista mañana a las cinco": "create_event",
        "manda un whatsapp a mamá diciendo que llego tarde": "send_whatsapp",
        "qué tiempo hace hoy": "other",
    }
    for text, expected in cases.items():
        assert client.post("/api/chat", json={"message": text}).json()["intent"] == expected


# --------------------------------------------------------------------------- persistencia


class _ManualClock:
    def __init__(self):
        from datetime import UTC, datetime

        self.now = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)

    def __call__(self):
        return self.now


def _service_with_repo(tiny_pipeline, repo, ai_client=None):
    from my_assistant.ai.client import MockAIClient
    from my_assistant.assistant.service import AssistantService
    from my_assistant.contacts import ContactBook
    from my_assistant.model.predict import IntentClassifier

    return AssistantService(
        IntentClassifier(tiny_pipeline, threshold=0.0), ai_client or MockAIClient(), repo,
        contacts=ContactBook.load(CONTACTS_EXAMPLE),
    )


def test_chat_logs_interaction_and_confirmed_label(tiny_pipeline, tmp_path):
    from my_assistant.storage import Repository

    repo = Repository(tmp_path / "app.db")
    service = _service_with_repo(tiny_pipeline, repo)
    client = TestClient(create_app(service=service, settings=Settings(log_dir=tmp_path)))
    text = "manda un whatsapp a mamá diciendo que llego tarde"
    data = client.post("/api/chat", json={"message": text}).json()
    client.post("/api/chat", json={"message": "qué tiempo hace hoy"})
    assert client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True}).status_code == 200

    rows = repo.list_interactions()
    assert len(rows) == 2
    assert rows[1]["text"] == text
    assert rows[1]["provider"] == "mock" and rows[1]["fallback"] is False
    assert rows[1]["latency_ms"] >= 0
    assert [(e["text"], e["label"]) for e in repo.labeled_examples()] == [(text, "send_whatsapp")]


def test_pending_action_survives_restart(tiny_pipeline, tmp_path):
    from my_assistant.storage import Repository

    path = tmp_path / "app.db"
    first = _service_with_repo(tiny_pipeline, Repository(path))
    action_id = first.handle("envía un correo a laura").action_id
    first.repository.close()

    second = _service_with_repo(tiny_pipeline, Repository(path))
    assert second.resolve(action_id, confirmed=True)["status"] == "confirmed"


def test_confirm_expired_action_returns_410(tiny_pipeline, tmp_path):
    from datetime import timedelta

    from my_assistant.storage import Repository

    clock = _ManualClock()
    service = _service_with_repo(tiny_pipeline, Repository(tmp_path / "app.db", clock=clock))
    client = TestClient(create_app(service=service, settings=Settings(log_dir=tmp_path)))
    action_id = client.post("/api/chat", json={"message": "envía un correo a laura"}).json()["action_id"]
    clock.now += service.pending_ttl + timedelta(seconds=1)
    r = client.post("/api/confirm", json={"action_id": action_id, "confirmed": True})
    assert r.status_code == 410
    assert "caducado" in r.json()["detail"]


class _BrokenLLM:
    """LLM que siempre falla: el FallbackAIClient debe decidir con sklearn."""

    name = "groq"

    def extract(self, task, text):
        from my_assistant.ai.client import AIClientError

        raise AIClientError("caído")

    def analyze(self, text, fallback_intent):
        from my_assistant.ai.client import AIClientError

        raise AIClientError("caído")


def test_llm_failure_is_logged_as_fallback(tiny_pipeline, tmp_path):
    from my_assistant.ai.client import FallbackAIClient, MockAIClient
    from my_assistant.storage import Repository

    repo = Repository(tmp_path / "app.db")
    service = _service_with_repo(tiny_pipeline, repo, FallbackAIClient(_BrokenLLM(), MockAIClient()))
    reply = service.handle("envía un correo a laura")
    assert reply.intent_source == "sklearn"
    row = repo.list_interactions()[0]
    assert row["provider"] == "groq" and row["fallback"] is True


# --------------------------------------------------------------------------- día 2: contrato y edición


@pytest.fixture()
def full_client(tiny_pipeline, tmp_path):
    """Cliente con agenda de ejemplo, SQLite en disco y «hoy» fijo (martes 8/12/2026)."""
    from datetime import date

    from my_assistant.ai.client import MockAIClient
    from my_assistant.assistant.service import AssistantService
    from my_assistant.contacts import ContactBook
    from my_assistant.model.predict import IntentClassifier
    from my_assistant.storage import Repository

    service = AssistantService(
        IntentClassifier(tiny_pipeline, threshold=0.0), MockAIClient(), Repository(tmp_path / "app.db"),
        contacts=ContactBook.load(CONTACTS_EXAMPLE), today=lambda: date(2026, 12, 8),
    )
    return TestClient(create_app(service=service, settings=Settings(log_dir=tmp_path)))


def test_predict_endpoint_contract(full_client):
    data = full_client.post("/api/predict", json={"text": "envía un correo a laura"}).json()
    assert data["contract_version"] == "1.0"
    assert data["label"] == "send_email"
    assert set(data["probabilities"]) == {"send_email", "create_event", "send_whatsapp", "other"}
    assert abs(sum(data["probabilities"].values()) - 1) < 1e-3
    assert data["confidence"] == max(data["probabilities"].values())


def test_predict_validates_input(full_client):
    assert full_client.post("/api/predict", json={"text": ""}).status_code == 422
    assert full_client.post("/api/predict", json={"text": "x" * 1001}).status_code == 422


def test_analyze_endpoint_normalizes_and_creates_no_action(full_client):
    data = full_client.post("/api/analyze", json={"text": "añade al calendario dentista mañana a las cinco"}).json()
    assert data["contract_version"] == "1.0"
    assert data["intent"] == "create_event" and data["actionable"] is True
    assert data["fields"]["date"] == "2026-12-09"
    assert data["fields"]["time"] == "17:00"
    assert data["missing"] == []
    assert data["sklearn"]["label"] == "create_event"
    assert full_client.get("/api/actions").json() == []


def test_analyze_out_of_scope(full_client):
    data = full_client.post("/api/analyze", json={"text": "qué tiempo hace hoy"}).json()
    assert data["intent"] == "other" and data["actionable"] is False and data["fields"] == {}


def test_chat_resolves_contact_email(full_client):
    data = full_client.post("/api/chat", json={"message": "envía un correo a laura sobre la cena"}).json()
    assert data["fields"]["to"] == "laura@example.com"
    assert data["fields"]["to_name"] == "Laura"
    assert "laura@example.com" in data["reply"]


def test_confirm_requires_missing_fields_then_accepts_edit(full_client):
    data = full_client.post("/api/chat", json={"message": "envía un correo a rosa sobre la cena"}).json()
    assert data["missing"] == ["to"]

    r = full_client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True})
    assert r.status_code == 422
    assert r.json()["detail"]["missing"] == ["to"]

    edited = {**data["fields"], "to": "rosa@example.com", "subject": "Cena del viernes"}
    r = full_client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True, "fields": edited})
    assert r.status_code == 200
    assert r.json()["fields"]["to"] == "rosa@example.com"
    stored = full_client.get("/api/actions", params={"status": "confirmed"}).json()[0]
    assert stored["fields"]["subject"] == "Cena del viernes"


def test_cancel_does_not_require_fields(full_client):
    data = full_client.post("/api/chat", json={"message": "envía un correo a rosa"}).json()
    r = full_client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": False})
    assert r.status_code == 200 and r.json()["status"] == "cancelled"


def test_actions_endpoint_filters_and_validates(full_client):
    full_client.post("/api/chat", json={"message": "manda un whatsapp a mamá diciendo que llego tarde"})
    assert len(full_client.get("/api/actions", params={"status": "pending"}).json()) == 1
    assert full_client.get("/api/actions", params={"status": "confirmed"}).json() == []
    assert full_client.get("/api/actions", params={"status": "raro"}).status_code == 422


# --------------------------------------------------------------------------- día 3: ejecución


def test_confirm_executes_and_records_result(full_client):
    data = full_client.post("/api/chat", json={"message": "manda un whatsapp a mamá diciendo que llego tarde"}).json()
    assert data["fields"]["phone"] == "34600000001"
    r = full_client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True}).json()
    assert r["execution"]["status"] == "ready"
    assert r["execution"]["links"][0]["url"].startswith("https://wa.me/34600000001?text=")
    stored = full_client.get("/api/actions", params={"status": "confirmed"}).json()[0]
    assert stored["execution_status"] == "ready"
    assert stored["execution"]["links"]


def test_email_is_simulated_by_default(full_client):
    data = full_client.post("/api/chat", json={"message": "envía un correo a laura sobre la cena"}).json()
    r = full_client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True}).json()
    assert r["execution"]["status"] == "simulated"
    assert r["reply"].startswith("🧪")
    assert r["execution"]["links"][0]["url"].startswith("mailto:laura@example.com")


def test_cancel_does_not_execute(full_client):
    data = full_client.post("/api/chat", json={"message": "envía un correo a laura sobre la cena"}).json()
    r = full_client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": False}).json()
    assert r["execution"] is None
    assert full_client.get("/api/actions", params={"status": "cancelled"}).json()[0]["execution_status"] is None


def test_calendar_ics_download(full_client):
    data = full_client.post("/api/chat", json={"message": "añade al calendario dentista mañana a las cinco"}).json()
    action_id = data["action_id"]
    # antes de confirmar no hay .ics
    assert full_client.get(f"/api/actions/{action_id}/calendar.ics").status_code == 404
    r = full_client.post("/api/confirm", json={"action_id": action_id, "confirmed": True}).json()
    ics_url = r["execution"]["links"][1]["url"]
    resp = full_client.get(ics_url)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/calendar")
    assert "attachment" in resp.headers["content-disposition"]
    assert "DTSTART:20261209T160000Z" in resp.text  # 17:00 Madrid


def test_health_reports_execution_mode(full_client):
    assert full_client.get("/health").json()["execution_mode"] == "dry_run"


def test_build_executors_from_settings():
    from my_assistant.api.app import build_executors

    assert build_executors(Settings(execution_mode="dry_run")).mode == "dry_run"
    # live sin credenciales: se simula (y se avisa en el log)
    assert build_executors(Settings(execution_mode="live", smtp_user="", smtp_password="")).mode == "dry_run"
    assert build_executors(Settings(execution_mode="live", smtp_user="u@x.com", smtp_password="p")).mode == "live"


# --------------------------------------------------------------------------- día 4: monitorización


def test_dashboard_page_served(full_client):
    r = full_client.get("/dashboard")
    assert r.status_code == 200
    assert "Monitorización" in r.text


def test_metrics_reflect_usage(full_client):
    a = full_client.post("/api/chat", json={"message": "manda un whatsapp a mamá diciendo que llego tarde"}).json()
    b = full_client.post("/api/chat", json={"message": "envía un correo a laura sobre la cena"}).json()
    full_client.post("/api/chat", json={"message": "qué tiempo hace hoy"})
    full_client.post("/api/confirm", json={"action_id": a["action_id"], "confirmed": True})
    full_client.post("/api/confirm", json={"action_id": b["action_id"], "confirmed": False})

    m = full_client.get("/api/metrics").json()
    assert m["service"]["status"] == "ok"
    assert m["service"]["execution_mode"] == "dry_run"
    usage = m["usage"]
    assert usage["interactions"]["total"] == 3
    assert usage["interactions"]["by_intent"]["other"] == 1
    assert usage["interactions"]["by_source"] == {"sklearn": 3}
    assert usage["interactions"]["latency_ms"]["p95"] >= usage["interactions"]["latency_ms"]["p50"] >= 0
    assert usage["actions"]["by_status"] == {"confirmed": 1, "cancelled": 1}
    assert usage["actions"]["by_execution"] == {"ready": 1}
    assert usage["actions"]["confirmation_rate"] == 0.5
    assert len(usage["interactions"]["per_day"]) == 14
    # el modelo real tiene metrics.json versionado
    assert m["model"]["test_f1_macro"] > 0.8
    assert set(m["model"]["f1_per_class"]) == {"send_email", "create_event", "send_whatsapp", "other"}


def test_interactions_and_logs_endpoints(full_client):
    full_client.post("/api/chat", json={"message": "envía un correo a laura"})
    rows = full_client.get("/api/interactions", params={"limit": 5}).json()
    assert rows[0]["text"] == "envía un correo a laura"
    logs = full_client.get("/api/logs", params={"limit": 50}).json()
    assert any("Tarea=" in line["message"] for line in logs)
    assert all(line["level"] in {"WARNING", "ERROR"} for line in full_client.get("/api/logs?level=WARNING").json())
    assert full_client.get("/api/logs", params={"level": "TRACE"}).status_code == 422


def test_admin_token_protects_operation_data(tiny_pipeline, tmp_path):
    from my_assistant.ai.client import MockAIClient
    from my_assistant.assistant.service import AssistantService
    from my_assistant.model.predict import IntentClassifier

    service = AssistantService(IntentClassifier(tiny_pipeline, threshold=0.0), MockAIClient())
    client = TestClient(create_app(service=service, settings=Settings(log_dir=tmp_path, admin_token="s3cret")))
    for path in ("/api/metrics", "/api/logs", "/api/interactions", "/api/actions"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer mal"}).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/api/metrics", params={"token": "s3cret"}).status_code == 200
    # el chat, la salud y el dashboard (la página) siguen siendo públicos
    assert client.get("/health").status_code == 200
    assert client.get("/dashboard").status_code == 200
    assert client.post("/api/chat", json={"message": "hola"}).status_code == 200


# --------------------------------------------------------------------------- día 5: robustez


def test_rate_limit_returns_429(tiny_pipeline, tmp_path):
    from my_assistant.ai.client import MockAIClient
    from my_assistant.assistant.service import AssistantService
    from my_assistant.model.predict import IntentClassifier

    service = AssistantService(IntentClassifier(tiny_pipeline, threshold=0.0), MockAIClient())
    client = TestClient(create_app(service=service, settings=Settings(log_dir=tmp_path, rate_limit_per_minute=2)))
    assert client.post("/api/predict", json={"text": "hola"}).status_code == 200
    assert client.post("/api/predict", json={"text": "hola"}).status_code == 200
    r = client.post("/api/predict", json={"text": "hola"})
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1
    # otra IP (detrás de un proxy) tiene su propio cupo; las rutas de lectura no se limitan
    assert client.post("/api/predict", json={"text": "hola"}, headers={"X-Forwarded-For": "1.2.3.4"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_metrics_include_real_eval_when_available(full_client, tmp_path):
    import json as _json

    from my_assistant.config import Settings as _S

    path = _S().real_metrics_path
    if path.exists():
        assert full_client.get("/api/metrics").json()["real_eval"]["n"] > 0
    else:
        assert full_client.get("/api/metrics").json()["real_eval"] is None
    _json.dumps(full_client.get("/api/metrics").json())
