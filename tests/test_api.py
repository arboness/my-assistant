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
    from my_assistant.model.predict import IntentClassifier

    return AssistantService(IntentClassifier(tiny_pipeline, threshold=0.0), ai_client or MockAIClient(), repo)


def test_chat_logs_interaction_and_confirmed_label(tiny_pipeline, tmp_path):
    from my_assistant.storage import Repository

    repo = Repository(tmp_path / "app.db")
    client = TestClient(create_app(service=_service_with_repo(tiny_pipeline, repo), settings=Settings(log_dir=tmp_path)))
    data = client.post("/api/chat", json={"message": "manda un whatsapp a mamá"}).json()
    client.post("/api/chat", json={"message": "qué tiempo hace hoy"})
    client.post("/api/confirm", json={"action_id": data["action_id"], "confirmed": True})

    rows = repo.list_interactions()
    assert len(rows) == 2
    assert rows[1]["text"] == "manda un whatsapp a mamá"
    assert rows[1]["provider"] == "mock" and rows[1]["fallback"] is False
    assert rows[1]["latency_ms"] >= 0
    assert repo.labeled_examples() == [
        {"text": "manda un whatsapp a mamá", "label": "send_whatsapp", "created_at": repo.labeled_examples()[0]["created_at"]}
    ]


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
