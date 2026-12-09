import smtplib
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, unquote, urlparse

import pytest

from my_assistant.executors import (
    CalendarExecutor,
    EmailExecutor,
    Executors,
    WhatsAppExecutor,
    build_ics,
    google_calendar_link,
    whatsapp_link,
)

EMAIL = {"to": "laura@example.com", "to_name": "Laura", "subject": "Cena", "body": "¿Quedamos el viernes?"}


class _FakeSMTP:
    """Sustituye a smtplib.SMTP y registra las llamadas."""

    instances: list["_FakeSMTP"] = []

    def __init__(self, host, port, timeout=None, fail_on=None):
        self.host, self.port, self.timeout = host, port, timeout
        self.calls: list[str] = []
        self.sent = []
        self.fail_on = fail_on
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.calls.append("quit")
        return False

    def _maybe_fail(self, step):
        self.calls.append(step)
        if self.fail_on == step:
            raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

    def starttls(self, context=None):
        self._maybe_fail("starttls")

    def login(self, user, password):
        self._maybe_fail("login")

    def send_message(self, msg):
        self._maybe_fail("send")
        self.sent.append(msg)


@pytest.fixture(autouse=True)
def _reset_smtp():
    _FakeSMTP.instances.clear()


def _live_email(**kw):
    return EmailExecutor(user="yo@gmail.com", password="app-pass", live=True, smtp_factory=_FakeSMTP, **kw)


# --------------------------------------------------------------------------- correo
def test_email_dry_run_does_not_connect_and_offers_mailto():
    result = EmailExecutor(user="yo@gmail.com", password="x", live=False, smtp_factory=_FakeSMTP).execute("a1", EMAIL)
    assert result.status == "simulated"
    assert _FakeSMTP.instances == []
    url = result.links[0]["url"]
    assert url.startswith("mailto:laura@example.com?")
    assert parse_qs(urlparse(url).query)["subject"] == ["Cena"]


def test_email_live_without_credentials_is_simulated():
    result = EmailExecutor(live=True, smtp_factory=_FakeSMTP).execute("a1", EMAIL)
    assert result.status == "simulated"
    assert "credenciales" in result.message
    assert _FakeSMTP.instances == []


def test_email_live_sends_with_starttls():
    result = _live_email().execute("a1", EMAIL)
    assert result.status == "sent"
    smtp = _FakeSMTP.instances[0]
    assert (smtp.host, smtp.port) == ("smtp.gmail.com", 587)
    assert smtp.calls == ["starttls", "login", "send", "quit"]
    msg = smtp.sent[0]
    assert msg["To"] == "Laura <laura@example.com>"
    assert msg["From"] == "yo@gmail.com"
    assert msg["Subject"] == "Cena"
    assert "viernes" in msg.get_content()


def test_email_header_with_accents_and_commas():
    msg = EmailExecutor().build_message({**EMAIL, "to_name": "Pérez, Lucía"})
    assert msg["To"].addresses[0].display_name == "Pérez, Lucía"
    assert msg["To"].addresses[0].addr_spec == "laura@example.com"


def test_email_live_ssl_port_skips_starttls():
    _live_email(port=465).execute("a1", EMAIL)
    assert "starttls" not in _FakeSMTP.instances[0].calls


def test_email_failure_is_reported_without_raising():
    def factory(host, port, timeout=None):
        return _FakeSMTP(host, port, timeout, fail_on="login")

    result = EmailExecutor(user="yo@gmail.com", password="mal", live=True, smtp_factory=factory).execute("a1", EMAIL)
    assert result.status == "failed"
    assert "SMTPAuthenticationError" in result.message
    assert result.links  # sigue ofreciendo el mailto


def test_email_connection_error_is_failed():
    def factory(host, port, timeout=None):
        raise OSError("sin red")

    result = EmailExecutor(user="u", password="p", live=True, smtp_factory=factory).execute("a1", EMAIL)
    assert result.status == "failed"


# --------------------------------------------------------------------------- calendario
EVENT = {"title": "Dentista, revisión", "date": "2026-12-09", "time": "17:30"}


def test_ics_timed_event_in_utc():
    ics = build_ics("abc", EVENT, "Europe/Madrid", timedelta(minutes=60), now=datetime(2026, 12, 8, tzinfo=UTC))
    assert ics.startswith("BEGIN:VCALENDAR\r\n") and ics.endswith("END:VCALENDAR\r\n")
    assert "DTSTART:20261209T163000Z" in ics  # 17:30 en Madrid (UTC+1 en diciembre)
    assert "DTEND:20261209T173000Z" in ics
    assert "SUMMARY:Dentista\\, revisión" in ics
    assert "UID:abc@my-assistant" in ics


def test_ics_all_day_event():
    event = {"title": "Vacaciones", "date": "2026-12-24", "time": ""}
    ics = build_ics("abc", event, "Europe/Madrid", timedelta(hours=1))
    assert "DTSTART;VALUE=DATE:20261224" in ics
    assert "DTEND;VALUE=DATE:20261225" in ics


def test_ics_folds_long_lines():
    ics = build_ics("abc", {"title": "x" * 200, "date": "2026-12-24", "time": ""}, "Europe/Madrid", timedelta(hours=1))
    assert all(len(line.encode()) <= 75 for line in ics.split("\r\n"))


def test_google_calendar_link():
    url = google_calendar_link(EVENT, "Europe/Madrid", timedelta(minutes=90))
    q = parse_qs(urlparse(url).query)
    assert url.startswith("https://calendar.google.com/calendar/render?")
    assert q["action"] == ["TEMPLATE"]
    assert q["dates"] == ["20261209T173000/20261209T190000"]
    assert q["ctz"] == ["Europe/Madrid"]
    assert q["text"] == ["Dentista, revisión"]


def test_calendar_executor_returns_links():
    result = CalendarExecutor().execute("abc123", EVENT)
    assert result.status == "ready"
    urls = [link["url"] for link in result.links]
    assert urls[0].startswith("https://calendar.google.com/")
    assert urls[1] == "/api/actions/abc123/calendar.ics"


# --------------------------------------------------------------------------- WhatsApp
def test_whatsapp_link_with_and_without_phone():
    assert whatsapp_link("34600000001", "llego tarde") == "https://wa.me/34600000001?text=llego%20tarde"
    assert whatsapp_link("", "hola").startswith("https://wa.me/?text=")


def test_whatsapp_executor():
    result = WhatsAppExecutor().execute("a1", {"to": "Mamá", "phone": "34600000001", "message": "¿cenamos?"})
    assert result.status == "ready"
    assert unquote(result.links[0]["url"]) == "https://wa.me/34600000001?text=¿cenamos?"


# --------------------------------------------------------------------------- despacho
def test_executors_dispatch_and_mode():
    ex = Executors.dry_run()
    assert ex.mode == "dry_run"
    assert ex.execute("send_whatsapp", "a1", {"to": "x", "phone": "", "message": "hola"}).status == "ready"
    assert ex.execute("other", "a1", {}).status == "failed"


def test_executors_turn_unexpected_errors_into_failed():
    class Boom:
        def execute(self, action_id, fields):
            raise RuntimeError("bug")

    ex = Executors(EmailExecutor(), CalendarExecutor(), Boom())
    result = ex.execute("send_whatsapp", "a1", {"message": "hola"})
    assert result.status == "failed" and "RuntimeError" in result.message
