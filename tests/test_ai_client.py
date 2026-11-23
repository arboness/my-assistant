from types import SimpleNamespace

import pytest

from my_assistant.ai.client import (
    AIClientError,
    FallbackAIClient,
    GroqAIClient,
    MockAIClient,
    build_ai_client,
)
from my_assistant.config import Settings


@pytest.fixture()
def mock():
    return MockAIClient()


def test_mock_whatsapp(mock):
    out = mock.extract("send_whatsapp", "manda un whatsapp a mamá diciendo que llego tarde")
    assert out == {"to": "mamá", "message": "llego tarde"}


def test_mock_email(mock):
    out = mock.extract("send_email", "envía un correo a laura sobre la reunión diciendo que se retrasa")
    assert out["to"] == "laura"
    assert out["subject"] == "la reunión"
    assert out["body"] == "se retrasa"


def test_mock_event(mock):
    out = mock.extract("create_event", "añade al calendario dentista mañana a las cinco")
    assert out["date"] == "mañana"
    assert out["time"] == "a las cinco"
    assert "dentista" in out["title"]


def test_mock_unknown_task_returns_empty(mock):
    assert mock.extract("other", "hola") == {}


def test_groq_client_tolerates_markdown_around_json():
    client = GroqAIClient("gsk_x", "m", client=_FakeGroq('```json\n{"to": "Ana", "message": "hola"}\n```'))
    assert client.extract("send_whatsapp", "...") == {"to": "Ana", "message": "hola"}


def test_fallback_uses_mock_on_invalid_json(mock):
    primary = GroqAIClient("gsk_x", "m", client=_FakeGroq(content="no json here"))
    out = FallbackAIClient(primary, mock).extract("send_whatsapp", "manda un whatsapp a juan diciendo hola")
    assert out["to"] == "juan"


class _FakeGroq:
    """Imita ``groq.Groq``: expone ``chat.completions.create`` y guarda los kwargs recibidos."""

    def __init__(self, content=None, exc=None):
        self.content, self.exc, self.kwargs = content, exc, None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs = kwargs
        if self.exc:
            raise self.exc
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def test_groq_client_parses_json_and_uses_json_mode():
    fake = _FakeGroq('{"title": "Dentista", "date": "mañana", "time": "17:00"}')
    client = GroqAIClient("gsk_x", "qwen/qwen3.8-27b", client=fake)
    out = client.extract("create_event", "dentista mañana a las cinco")
    assert out == {"title": "Dentista", "date": "mañana", "time": "17:00"}
    assert fake.kwargs["model"] == "qwen/qwen3.8-27b"
    assert fake.kwargs["response_format"] == {"type": "json_object"}


def test_groq_client_wraps_errors():
    client = GroqAIClient("gsk_x", "m", client=_FakeGroq(exc=ConnectionError("down")))
    with pytest.raises(AIClientError):
        client.extract("send_whatsapp", "...")


def test_groq_client_requires_key():
    with pytest.raises(AIClientError):
        GroqAIClient("", "m", client=_FakeGroq("{}"))


def test_groq_fallback_to_mock(mock):
    primary = GroqAIClient("gsk_x", "m", client=_FakeGroq(exc=TimeoutError("timeout")))
    out = FallbackAIClient(primary, mock).extract("send_whatsapp", "manda un whatsapp a juan diciendo hola")
    assert out == {"to": "juan", "message": "hola"}


def test_mock_analyze_uses_sklearn_intent(mock):
    a = mock.analyze("manda un whatsapp a juan diciendo hola", "send_whatsapp")
    assert (a.intent, a.source) == ("send_whatsapp", "sklearn")
    assert a.fields == {"to": "juan", "message": "hola"}


def test_groq_analyze_classifies_and_extracts():
    fake = _FakeGroq('{"intent": "send_whatsapp", "fields": {"to": "juan", "message": "hola", "extra": "x"}}')
    a = GroqAIClient("gsk_x", "m", client=fake).analyze("envía un wasa a juan diciendo hola", "send_email")
    assert (a.intent, a.source) == ("send_whatsapp", "groq")  # el LLM corrige a sklearn
    assert a.fields == {"to": "juan", "message": "hola"}  # claves sobrantes eliminadas
    assert "send_email" not in fake.kwargs["messages"][1]["content"]  # sklearn no se le chiva


def test_groq_analyze_other_has_no_fields():
    fake = _FakeGroq('{"intent": "other", "fields": {"x": "y"}}')
    a = GroqAIClient("gsk_x", "m", client=fake).analyze("qué tiempo hace", "other")
    assert (a.intent, a.fields) == ("other", {})


def test_groq_analyze_rejects_unknown_intent():
    fake = _FakeGroq('{"intent": "pedir_pizza", "fields": {}}')
    with pytest.raises(AIClientError):
        GroqAIClient("gsk_x", "m", client=fake).analyze("pide una pizza", "other")


def test_fallback_analyze_uses_sklearn_when_llm_fails(mock):
    primary = GroqAIClient("gsk_x", "m", client=_FakeGroq(exc=TimeoutError("timeout")))
    a = FallbackAIClient(primary, mock).analyze("manda un whatsapp a juan diciendo hola", "send_whatsapp")
    assert (a.intent, a.source) == ("send_whatsapp", "sklearn")
    assert a.fields["to"] == "juan"


def test_build_ai_client():
    assert build_ai_client("mock").name == "mock"
    assert build_ai_client("groq", token=None).name == "mock"  # sin clave -> mock
    assert build_ai_client("groq", token="gsk_x", model="m").name == "groq"
    with pytest.raises(ValueError):
        build_ai_client("hf")  # Hugging Face ya no está soportado


def test_settings_groq_key_and_default_model(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_main")
    monkeypatch.setenv("GROQ_MODEL", "")
    s = Settings()
    assert s.ai_token == "gsk_main"
    assert s.ai_model == "qwen/qwen3.8-27b"
    monkeypatch.setenv("AI_PROVIDER", "mock")
    assert Settings().ai_token is None
