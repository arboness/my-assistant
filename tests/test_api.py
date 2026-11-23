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
    settings = Settings(model_path=MODEL, ai_provider="mock", log_dir=tmp_path)
    client = TestClient(create_app(settings=settings))
    cases = {
        "envía un correo a laura sobre la reunión": "send_email",
        "añade al calendario dentista mañana a las cinco": "create_event",
        "manda un whatsapp a mamá diciendo que llego tarde": "send_whatsapp",
        "qué tiempo hace hoy": "other",
    }
    for text, expected in cases.items():
        assert client.post("/api/chat", json={"message": text}).json()["intent"] == expected
